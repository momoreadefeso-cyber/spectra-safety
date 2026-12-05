import os, re, cv2, numpy as np
class _OpenCVOCRFallback:
    def __init__(self):
        base = os.path.join('spectra_env', 'Lib', 'site-packages', 'rapidocr_onnxruntime', 'models')
        rec_path = os.path.join(base, 'ch_PP-OCRv3_rec_infer.onnx')
        det_path = os.path.join(base, 'ch_PP-OCRv3_det_infer.onnx')
        self.rec_net = cv2.dnn.readNetFromONNX(rec_path)
        self.det_net = cv2.dnn.readNetFromONNX(det_path)
        keys_p = os.path.join('module_1_perception', 'ppocr_keys.txt')
        self.chars = open(keys_p, encoding='utf-8').read().splitlines()
    def _rec_crop(self, img):
        h, w = img.shape[:2]
        tw = max(48, min(640, int(w * (48.0 / max(1, h)))))
        res = cv2.resize(img, (tw, 48), interpolation=cv2.INTER_CUBIC)
        blob = np.transpose((res.astype(np.float32) / 255.0 - 0.5) / 0.5, (2, 0, 1))[None, ...]
        self.rec_net.setInput(blob)
        preds = self.rec_net.forward()[0]
        ids, probs = np.argmax(preds, axis=-1), np.max(preds, axis=-1)
        out, sc, prev = [], [], 0
        for i, p in zip(ids, probs):
            if i != 0 and i != prev and i < len(self.chars):
                out.append(self.chars[i]); sc.append(float(p))
            prev = i
        return ''.join(out), (float(np.mean(sc)) if sc else 0.0)
    def __call__(self, img, use_det=True, use_cls=False, use_rec=True):
        if not use_det:
            txt, conf = self._rec_crop(img)
            return [[txt, conf]], 0.0
        ih, iw = img.shape[:2]
        inp = cv2.resize(img, (960, 640))
        blob = np.transpose((inp.astype(np.float32) / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225], (2, 0, 1))[None, ...].astype(np.float32)
        self.det_net.setInput(blob)
        prob = cv2.resize(self.det_net.forward()[0, 0], (iw, ih))
        cnts, _ = cv2.findContours((prob > 0.12).astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        results = []
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            if w < 14 or h < 6: continue
            px1, py1 = max(0, x - int(w * 0.25)), max(0, y - int(h * 0.15))
            px2, py2 = min(iw, x + w + int(w * 0.25)), min(ih, y + h + int(h * 0.15))
            txt, conf = self._rec_crop(img[py1:py2, px1:px2])
            box = [[px1, py1], [px2, py1], [px2, py2], [px1, py2]]
            results.append([box, txt, conf])
        return results, 0.0
class ALPREngine:
    VEHICLE_CLASSES = {'vehicle', 'car', 'bus', 'truck', 'motorcycle'}
    IGNORE_WORDS = {'ABUJA', 'PABUJA', 'RABUJAO', 'LAGOS', 'NIGERIA', 'FEDERAL', 'REPUBLIC', 'TAXBOARD', 'TAYBOARN', 'STATE', 'CENTRE', 'EXCELLENCE', 'ICIR', 'GLK350', 'GLKSSO', 'DRUEEA', 'RIVERS', 'TREASURE', 'NATION'}
    NG_PLATE_RE = re.compile(r'[A-Z]{2,3}[0-9]{2,4}[A-Z]{0,3}$')
    TO_ALPHA = {'0': 'O', '1': 'I', '2': 'Z', '4': 'A', '5': 'S', '6': 'G', '8': 'B'}
    TO_DIGIT = {'O': '0', 'Q': '0', 'D': '0', 'I': '1', 'L': '1', 'Z': '2', 'S': '5', 'B': '8'}
    def __init__(self, min_confidence=0.55):
        self.min_confidence = min_confidence
        try:
            from rapidocr_onnxruntime import RapidOCR
            self.ocr = RapidOCR()
        except Exception:
            self.ocr = _OpenCVOCRFallback()
    def _normalize_ng_plate(self, t):
        s = re.sub(r'[' + chr(94) + r'A-Z0-9]', '', (t or '').upper())
        if len(s) == 8 and sum(c.isalpha() for c in s[:3]) >= 2 and sum(c.isdigit() for c in s[3:6]) >= 2:
            p1 = ''.join(self.TO_ALPHA.get(c, c) for c in s[:3])
            p2 = ''.join(self.TO_DIGIT.get(c, c) for c in s[3:6])
            p3 = ''.join(self.TO_ALPHA.get(c, c) for c in s[6:8])
            if p3.endswith('F') and p1 in {'KSF', 'LSD', 'APP', 'EPE', 'IKJ', 'KJA', 'LND', 'MUS', 'SMK', 'SUR', 'GGE', 'AGL', 'AKD', 'BDG', 'EKY', 'FKJ', 'FST', 'KTU', 'MUSH', 'OSH'}: p3 = p3[0] + 'E'
            return p1 + p2 + p3
        return s
    def _score_candidate(self, cleaned, conf):
        if not (4 <= len(cleaned) <= 10) or conf < self.min_confidence: return -1.0
        if cleaned in self.IGNORE_WORDS or cleaned.isalpha(): return -1.0
        if cleaned.isdigit(): return conf - 0.15
        bonus = 0.35 if self.NG_PLATE_RE.match(cleaned) else 0.15
        return conf + bonus
    def read_plate(self, frame, detection):
        if detection.get('label', '').lower() not in self.VEHICLE_CLASSES: return None
        bx1, by1, bx2, by2 = detection['bbox']
        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = max(0, bx1), max(0, by1), min(fw, bx2), min(fh, by2)
        if x2 - x1 < 30 or y2 - y1 < 30: return None
        crop = frame[y1:y2, x1:x2]
        ocr_out, _ = self.ocr(crop, use_det=True, use_cls=False, use_rec=True)
        best, best_score = None, -1.0
        for item in (ocr_out or []):
            box, text, conf = item[0], item[1], float(item[2])
            cleaned = self._normalize_ng_plate(text)
            rank = self._score_candidate(cleaned, conf)
            if rank > best_score:
                b = np.array(box)
                best_score = rank
                best = {'text': cleaned, 'confidence': round(conf, 2), 'bbox': [x1+int(b[:,0].min()), y1+int(b[:,1].min()), x1+int(b[:,0].max()), y1+int(b[:,1].max())]}
        return best
