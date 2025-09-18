import torch
from ultralytics import YOLO

class Detector:
    def __init__(self, model_name="yolov8n.pt", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = YOLO(model_name)

    def run(self, video_path, conf=0.4, save_dir="outputs"):
        """
        Run object detection on a video and save annotated output.
        Returns list of detections per frame.
        """
        results = self.model.predict(video_path, conf=conf, save=True, project=save_dir, name="det")
        dets = []
        for r in results:
            frame_dets = []
            for b in r.boxes:
                cls_name = self.model.names[int(b.cls)]
                frame_dets.append({
                    "cls": cls_name,
                    "conf": float(b.conf),
                    "xyxy": b.xyxy.cpu().numpy().tolist()[0]
                })
            dets.append(frame_dets)
        return dets

if __name__ == "__main__":
    d = Detector()
    out = d.run("sample.mp4")
    print(out[:2])
