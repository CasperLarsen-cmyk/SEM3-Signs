import cv2 as cv
import numpy as np
import os

from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
from torchvision.transforms import v2
from torchvision.models import mobilenet_v2
import torch.nn.functional as F

import DamageClassification as dc

import torchvision.transforms.functional as FT

resize = v2.Resize(160)

def main():
    font_path = "dejavusans.ttf"
    fnt = ImageFont.truetype(font_path, size=20)
    Video = cv.VideoCapture(0)
    Detection = YOLO("./runs/detect/train-25/weights/best.pt")
    DamageClassifier = dc.MakeModel()
    while True:
        Goodie, frame = Video.read()
        pill = CvToPIL(frame)
        detections = Detection(pill, verbose = False)

        labelledIm = labelImage(pill, detections[0])
        w, h = labelledIm.size
        nw, nh = int(w + h / 3), int(h / 3)
        outputimage = Image.new("RGB", (nw, h))
        outputimage.paste(labelledIm, None)

        for i in range(len(detections[0])):
            x1, y1, x2, y2 = detections[0].boxes.xyxy[i].cpu().numpy()

            chopped = pill.crop((x1, y1, x2, y2))
            
            res = DamageClassifier(dc.PreProcess(chopped).unsqueeze(0)).squeeze()[:6]
            res = F.softmax(res, 0)
            topCertainty, topClass = res.topk(1)
            #print(res)
            if i < 3:
                rect = resize(chopped)
                dr = ImageDraw.Draw(rect, "RGB")
                dr.rectangle((0, 0, nh, 20), fill="white")
                dr.text((0, 0), f"{dc.ReverseLD[topClass.item()]}: {topCertainty.item()}", fill="black", font=fnt)
                outputimage.paste(rect, (w, i * nh))

        
        

        d = PILToCv(outputimage)
        cv.imshow("HUSS", d)
        cv.waitKey(100)

colors = [
    [255, 0, 0],
    [255, 0, 0],
    [255, 0, 0],
    [255, 255, 0],
    [0, 255, 255],
    [255, 0, 255],
]

def labelImage(Image, labels):
    copy = Image.copy()
    drawer = ImageDraw.Draw(copy, "RGBA")

    for i in range(len(labels.boxes.cls)):
        x1, y1, x2, y2 = labels.boxes.xyxy[i]
        boxClass = int(labels.boxes.cls[i])
        conf = labels.boxes.conf[i]

        color = colors[boxClass % len(colors)]

        text = f"{labels.names[0]}: {conf:.2f}"
        textPos = (x1, y1 + (y2 - y1))
        textBox = drawer.textbbox(textPos, text)
        drawer.rectangle(textBox, fill="white")
        drawer.text(textPos, text, fill="black")
        drawer.rectangle((x1, y1, x2, y2), fill=tuple(color+[50]), outline=tuple(color+[255]), width=1)
    return copy

def CvToPIL(image):
    image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
    return Image.fromarray(image)

def PILToCv(image):
    Tmp = np.array(image)
    return cv.cvtColor(Tmp, cv.COLOR_BGR2RGB)

def TensorToPIL(image):
    return FT.to_pil_image(image[:3])

main()