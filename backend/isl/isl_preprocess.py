import os, cv2, numpy as np, torch, torch.nn as nn, json, tempfile
from pathlib import Path
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class ISLClassifier(nn.Module):
    def __init__(self, input_dim=146, hidden_dim=128, num_layers=2, num_classes=50, dropout=0.3):
        super(ISLClassifier, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim, hidden_size=hidden_dim, num_layers=num_layers,
            batch_first=True, bidirectional=True, dropout=dropout if num_layers > 1 else 0
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, num_classes)
        )
    def forward(self, x):
        lstm_out, (h_n, c_n) = self.lstm(x)
        last_hidden = torch.cat([h_n[-2], h_n[-1]], dim=1)
        return self.classifier(last_hidden)

def process_frames_to_features(frames, max_frames=40, models_dir="models"):
    """Extracts the model's 146-dim features from a sequence of BGR frames."""
    if not frames:
        return None
    if len(frames) > max_frames:
        indices = np.linspace(0, len(frames) - 1, max_frames, dtype=int)
        frames = [frames[i] for i in indices]

    models_dir = Path(models_dir).expanduser().resolve()
    hand_model = models_dir / "hand_landmarker.task"
    pose_model = models_dir / "pose_landmarker.task"
    if not hand_model.is_file() or not pose_model.is_file():
        raise FileNotFoundError(f"MediaPipe model files not found in {models_dir}")

    features_list = []
    base_options_hand = python.BaseOptions(model_asset_path=str(hand_model))
    options_hand = vision.HandLandmarkerOptions(base_options=base_options_hand, running_mode=vision.RunningMode.IMAGE, num_hands=2)
    base_options_pose = python.BaseOptions(model_asset_path=str(pose_model))
    options_pose = vision.PoseLandmarkerOptions(base_options=base_options_pose, running_mode=vision.RunningMode.IMAGE)

    hand_landmarker = vision.HandLandmarker.create_from_options(options_hand)
    pose_landmarker = vision.PoseLandmarker.create_from_options(options_pose)
    try:
        for frame in frames:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            h_res = hand_landmarker.detect(mp_image)
            p_res = pose_landmarker.detect(mp_image)

            feat = np.zeros(146, dtype=np.float32)

            if p_res.pose_landmarks and len(p_res.pose_landmarks) > 0:
                lm = p_res.pose_landmarks[0]
                l_sh, r_sh = np.array([lm[11].x, lm[11].y]), np.array([lm[12].x, lm[12].y])
                sh_mid = (l_sh + r_sh) / 2.0
                sh_width = max(np.linalg.norm(l_sh - r_sh), 1e-5)
                for i, pt in enumerate([0, 11, 12, 13, 14, 15, 16]):
                    feat[i*2 : i*2+2] = (np.array([lm[pt].x, lm[pt].y]) - sh_mid) / sh_width
                feat[14:16] = (np.array([lm[15].x, lm[15].y]) - sh_mid) / sh_width
                feat[16:18] = (np.array([lm[16].x, lm[16].y]) - sh_mid) / sh_width

            if h_res.hand_landmarks:
                for i, h_lm in enumerate(h_res.hand_landmarks[:2]):
                    label = h_res.handedness[i][0].category_name if h_res.handedness else ("Left" if i == 0 else "Right")
                    pts = np.array([[p.x, p.y, p.z] for p in h_lm]) - np.array([h_lm[0].x, h_lm[0].y, h_lm[0].z])
                    flat_pts = (pts / max(np.max(np.linalg.norm(pts, axis=1)), 1e-5)).flatten()
                    if label == "Left": feat[18:81] = flat_pts; feat[144] = 1
                    else: feat[81:144] = flat_pts; feat[145] = 1

            features_list.append(feat)
    finally:
        hand_landmarker.close()
        pose_landmarker.close()

    if not features_list: return None
    if len(features_list) < max_frames:
        features_list.extend([np.zeros(146, dtype=np.float32)] * (max_frames - len(features_list)))
    return np.array(features_list[:max_frames])


def process_video_to_features(video_path, max_frames=40, models_dir="models"):
    """Extract features from a video using explicit MediaPipe asset paths."""
    cap = cv2.VideoCapture(video_path)
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames == 0: return None
        indices = np.linspace(0, total_frames - 1, max_frames, dtype=int)
        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret: frames.append(frame)
        return process_frames_to_features(frames, max_frames=max_frames, models_dir=models_dir)
    finally:
        cap.release()

class ISLPredictor:
    def __init__(self, model_path="isl_model.pth", label_mapping_path="label_mapping.json", models_dir="models", device="cpu"):
        with open(label_mapping_path, "r") as f:
            self.label_mapping = {int(k): v for k, v in json.load(f).items()}
            
        self.device = torch.device(device)
        self.model = ISLClassifier(num_classes=len(self.label_mapping)).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        self.models_dir = models_dir
        self.threshold = 0.60

    def _predict_features(self, features, timestamp=0.0):
        if features is None:
            return {"type": "sign", "model": "isl_classifier", "label": "uncertain", "confidence": 0.0, "timestamp": timestamp}
            
        tensor_in = torch.tensor(features).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor_in)
            probs = torch.softmax(logits, dim=1)[0]
            conf, pred_idx = torch.max(probs, dim=0)
            
        conf = conf.item()
        pred_label = self.label_mapping[pred_idx.item()]
        
        if conf < self.threshold:
            pred_label = "uncertain"
            
        return {
            "type": "sign",
            "model": "isl_classifier",
            "label": pred_label,
            "confidence": round(conf, 4),
            "timestamp": timestamp
        }

    def predict(self, video_path, timestamp=0.0):
        features = process_video_to_features(video_path, models_dir=self.models_dir)
        return self._predict_features(features, timestamp)

    def predict_frames(self, frames_bgr, timestamp=0.0):
        features = process_frames_to_features(frames_bgr, models_dir=self.models_dir)
        return self._predict_features(features, timestamp)


import string, re

def map_text_to_isl(text):
    """Maps text to ISL sign assets and detects emergencies."""
    # Load vocab (assuming isl_vocabulary.json is in the same folder)
    import os, json
    vocab_path = os.path.join(os.path.dirname(__file__), "isl_vocabulary.json")
    with open(vocab_path, "r") as f:
        vocab = json.load(f)
        
    emergency_keywords = ["help", "fire", "doctor", "ambulance", "emergency", "hospital", "police", "sick"]

    # English function words do not generally have one-word equivalents in ISL.
    # Leave them out rather than presenting them as unsupported vocabulary.
    function_words = {
        "a", "an", "the", "and", "or", "but", "if", "to", "of", "in", "on", "at", "for",
        "from", "with", "by", "as", "is", "am", "are", "was", "were", "be", "been", "being",
        "do", "does", "did", "have", "has", "had", "can", "could", "will", "would", "shall",
        "should", "may", "might", "must"
    }
    
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = text.split()
    
    result = []
    emergency_triggered = False
    matched_emergency_word = None
    
    synonyms = {
        "hi": "hello", "hey": "hello", "thanks": "thank you", "thankyou": "thank you",
        "dad": "father", "bro": "brother",
        "big": "big large", "large": "big large", "small": "small little", "little": "small little",
        "shop": "store or shop", "store": "store or shop", "cellphone": "cell phone", "phone": "cell phone",
        "cellphones": "cell phone", "phones": "cell phone", "t-shirt": "t-shirt", "tshirt": "t-shirt",
        # Common inflections of available noun clips. Keep this curated so verbs such as "falls"
        # are not silently turned into nouns.
        "banks": "bank", "birds": "bird", "boys": "boy", "brothers": "brother", "cars": "car",
        "cows": "cow", "dogs": "dog", "fans": "fan", "fathers": "father", "girls": "girl",
        "hats": "hat", "houses": "house", "pens": "pen", "priests": "priest", "teachers": "teacher",
        "windows": "window", "years": "year", "doctors": "doctor", "hospitals": "hospital",
        "train tickets": "train ticket", "stores": "store or shop",
        "shops": "store or shop", "store or shops": "store or shop", "cell phones": "cell phone"
    }
    
    full_text = " ".join(tokens)
    # Normalize curated multi-word variants before matching the vocabulary's multi-word glosses.
    for phrase, canonical in sorted(synonyms.items(), key=lambda item: len(item[0]), reverse=True):
        if " " in phrase:
            pattern = r"(?<!\w)" + re.escape(phrase) + r"(?!\w)"
            full_text = re.sub(pattern, canonical.replace(" ", "_"), full_text)
    multi_word_classes = [c for c in vocab.keys() if " " in c]
    
    for phrase in multi_word_classes:
        if phrase in full_text:
            full_text = full_text.replace(phrase, phrase.replace(" ", "_"))
    
    tokens = full_text.split()
    
    for token in tokens:
        token = token.replace("_", " ")
        if token in function_words:
            continue
        word_to_check = synonyms.get(token, token)
        
        if word_to_check in emergency_keywords or token in emergency_keywords:
            emergency_triggered = True
            if not matched_emergency_word:
                matched_emergency_word = token
            
        if word_to_check in vocab:
            result.append({
                "word": token, "sign_available": True,
                "asset": vocab[word_to_check], "fallback": None
            })
        else:
            result.append({
                "word": token, "sign_available": False,
                "asset": None, "fallback": "fingerspell"
            })
            
    final_response = {"mapping": result, "emergency": emergency_triggered}
    if emergency_triggered:
        final_response["matched_emergency_word"] = matched_emergency_word
        
    return final_response
