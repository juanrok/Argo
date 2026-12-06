"""Argo: detector de voz sintetica.
    from infer import ArgoDetector
    det = ArgoDetector("argo_clf.pt")
    print(det.predict("audio.wav"))
"""
import numpy as np, torch, torchaudio
import torchaudio.functional as AF
from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor
from model import build_classifier

class ArgoDetector:
    def __init__(self, ckpt_path="argo_clf.pt", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(ckpt_path, map_location=self.device)
        a = ck["arch"]
        self.clf = build_classifier(a["in_dim"], a["hidden"], a["dropout"]).to(self.device).eval()
        self.clf.load_state_dict(ck["state_dict"])
        self.feat = Wav2Vec2FeatureExtractor.from_pretrained(ck["extractor"])
        self.xlsr = Wav2Vec2Model.from_pretrained(ck["extractor"]).to(self.device).eval()
        for p in self.xlsr.parameters(): p.requires_grad_(False)
        self.sr = ck["sample_rate"]; self.W = int(ck["window_seconds"] * self.sr)

    def _telefono(self, w):
        x = w.unsqueeze(0)
        x = AF.highpass_biquad(x, self.sr, 300); x = AF.lowpass_biquad(x, self.sr, 3400)
        x = AF.resample(x, self.sr, 8000).clamp(-1, 1)
        x = torchaudio.transforms.MuLawDecoding(256)(torchaudio.transforms.MuLawEncoding(256)(x))
        return AF.resample(x, 8000, self.sr).squeeze(0)

    def _ventanas(self, w):
        o = []
        for i in range(0, max(1, len(w)), self.W):
            c = w[i:i + self.W]
            if len(c) < self.W:
                if len(c) < self.W // 2: break
                c = torch.nn.functional.pad(c, (0, self.W - len(c)))
            o.append(c)
        return o

    @torch.no_grad()
    def _probs(self, path, apply_phone=True):
        w, sr = torchaudio.load(path)
        w = w.mean(0) if w.shape[0] > 1 else w.squeeze(0)
        if sr != self.sr: w = AF.resample(w, sr, self.sr)
        if apply_phone: w = self._telefono(w)
        ws = self._ventanas(w)
        if not ws: return np.array([])
        inp = self.feat([x.numpy() for x in ws], sampling_rate=self.sr,
                        return_tensors="pt", padding=True).input_values.to(self.device)
        h = self.xlsr(inp).last_hidden_state.float().mean(1)
        return torch.sigmoid(self.clf(h).squeeze(-1)).cpu().numpy()

    def predict(self, path, threshold=0.5, apply_phone=True):
        p = self._probs(path, apply_phone)
        if p.size == 0: return {"error": "audio demasiado corto"}
        return {
            "riesgo": round(float(p.mean()) * 100, 1),
            "etiqueta": "sintetico/escalar" if p.mean() > threshold else "voz real",
            "ventanas": int(len(p)),
            "segmentos_sospechosos": [
                {"inicio_s": i * 4, "fin_s": (i + 1) * 4, "riesgo": round(float(x) * 100, 1)}
                for i, x in enumerate(p) if x > threshold],
        }
