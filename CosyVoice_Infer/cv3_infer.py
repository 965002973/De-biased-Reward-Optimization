"""CosyVoice3 推理：merged 模型生成 speech token，再由 CosyVoice3 解码。

Prompt、采样约束和解码方式与 CosyVoice3 训练流程保持一致。
"""
import os, sys, json, re, glob, random, argparse
import torch, soundfile as sf, librosa

CVLLM = "/path/to/RL_TTS_Codes/mair-hub-main/rl-tutorial/cosyvoice_llm"
sys.path.insert(0, CVLLM)
from transformers import AutoTokenizer, AutoModelForCausalLM, LogitsProcessor, LogitsProcessorList

_ALLOWED = list(range(151663, 158224)) + [158224, 158225, 158226]
class SpeechOnly(LogitsProcessor):
    def __init__(self, device):
        self.allowed = torch.tensor(_ALLOWED, device=device)
    def __call__(self, input_ids, scores):
        mask = torch.full_like(scores, float("-inf"))
        mask[:, self.allowed] = scores[:, self.allowed]
        return mask

ap = argparse.ArgumentParser()
ap.add_argument("--rank", type=int, default=0)
ap.add_argument("--world", type=int, default=1)
ap.add_argument("--device", type=int, default=0)
ap.add_argument("--model", default="/path/to/checkpoints/GRPO_Qwen2_5Omni_asr_combined/CosyVoice3_Qwen2.5omni_Reward_tokenfix/global_step_468/merged_hf_model")
ap.add_argument("--token2wav", default="/path/to/RL_Models/CosyVoice3-0.5B")
ap.add_argument("--texts", default="/path/to/grpo/sad_texts_200.json")
ap.add_argument("--ravdess", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts", "ravdess"))
ap.add_argument("--out", default="/path/to/grpo/cv3_ser_1000")
ap.add_argument("--temp", type=float, default=1.0)
ap.add_argument("--topp", type=float, default=0.8)
ap.add_argument("--greedy", type=int, default=0)
ap.add_argument("--train_recipe", type=int, default=0)
ap.add_argument("--cv2", type=int, default=0)  
args = ap.parse_args()
MIN_RATIO, MAX_RATIO, RESP_LEN = 2, 20, 1024
if args.cv2:
    from token2wav import CosyVoice2_Token2Wav as Token2Wav
    EOS = [158224, 158225, 158226]
else:
    from token2wav_cv3 import CosyVoice3_Token2Wav as Token2Wav
    EOS = 158225
os.makedirs(args.out, exist_ok=True)
torch.cuda.set_device(args.device)
dev = torch.device(f"cuda:{args.device}")

EMOS = ["angry", "happy", "neutral", "sad", "surprised"]
# RAVDESS filename: mod-voc-EMO-INT-stmt-rep-actor.wav ; EMO:01neu 03hap 04sad 05ang 08sur ; INT 02=strong
EMO_CODE = {"neutral": "01", "happy": "03", "sad": "04", "angry": "05", "surprised": "08"}

def build_pool():
    pool = {e: [] for e in EMOS}
    for w in sorted(glob.glob(os.path.join(args.ravdess, "Actor_*", "*.wav"))):
        parts = os.path.basename(w).split(".")[0].split("-")
        if len(parts) < 4:
            continue
        emo_c, inten = parts[2], parts[3]
        for e in EMOS:
            if EMO_CODE[e] == emo_c:
                if e == "neutral" or inten == "02":  # neutral normal, others strong
                    pool[e].append(w)
    return pool

def build_prompt(text, emotion):
    target_text = str(text).strip()
    emotion_name = str(emotion).strip().lower() or "neutral"
    article = "an" if emotion_name[0] in "aeiou" else "a"
    instruction = f"You are a helpful assistant. Speak the following sentence in {article} {emotion_name} tone."
    return f"{instruction}<|endofprompt|>{target_text}"

def extract_ids(s):
    return [int(n) for n in re.findall(r"<\|s_(\d+)\|>", s)]

# load texts
tx = json.load(open(args.texts))
texts = [(t["text"] if isinstance(t, dict) else str(t)) for t in tx]
texts = [t for t in texts if t.strip()]
pool = build_pool()
if args.rank == 0:
    print("pool sizes:", {e: len(v) for e, v in pool.items()}, flush=True)

# tasks
tasks = []
gid = 0
for t in texts:
    for e in EMOS:
        tasks.append((gid, t, e)); gid += 1
mine = [tk for i, tk in enumerate(tasks) if i % args.world == args.rank]

tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(dev).eval()
t2w = Token2Wav(args.token2wav, device_id=args.device)
print(f"[rank{args.rank}] loaded, {len(mine)} tasks", flush=True)

done = 0
for gid, text, emo in mine:
    outp = os.path.join(args.out, f"{gid:04d}_{emo}.wav")
    if os.path.exists(outp):
        done += 1; continue
    prompt_wav = random.Random(gid).choice(pool.get(emo) or pool["neutral"])
    content = build_prompt(text, emo)
    ids = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                  return_tensors="pt", add_generation_prompt=True)
    if not torch.is_tensor(ids):
        ids = ids["input_ids"]
    ids = ids.to(dev)
    tt = len(tok.encode(str(text).strip(), add_special_tokens=False))
    maxn = min(MAX_RATIO * tt, RESP_LEN)
    minn = min(MIN_RATIO * tt, max(maxn - 1, 1))
    gkw = dict(max_new_tokens=maxn, min_new_tokens=minn, eos_token_id=EOS, pad_token_id=151643,
               do_sample=True, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
               logits_processor=LogitsProcessorList([SpeechOnly(dev)]))
    if args.greedy:
        gkw.update(do_sample=False)
    with torch.no_grad():
        out = model.generate(input_ids=ids, **gkw)
    gen = out[0][ids.shape[1]:-1]
    sp = extract_ids(tok.batch_decode(gen, skip_special_tokens=False)[0] if False else tok.decode(gen, skip_special_tokens=False))
    if len(sp) == 0:
        print(f"[rank{args.rank}] empty {gid}_{emo}", flush=True); continue
    pa, _ = librosa.load(prompt_wav, sr=16000)
    pa = torch.from_numpy(pa).float()
    try:
        wavs = t2w.forward([sp], [pa], [16000])
        w = wavs[0].squeeze().detach().cpu().numpy()
        sf.write(outp, w, getattr(t2w, "output_sample_rate", 24000))
        done += 1
        if done % 20 == 0:
            print(f"[rank{args.rank}] {done}/{len(mine)}", flush=True)
    except Exception as ex:
        print(f"[rank{args.rank}] ERR {gid}_{emo} {type(ex).__name__} {str(ex)[:150]}", flush=True)
print(f"[rank{args.rank}] DONE {done}/{len(mine)}", flush=True)
