# Training report
- Datasets (both CC BY 4.0): keremberke/pothole-segmentation and Roboflow potholes-detection-segmentation. Crack: DeepCrack (research use; see its repo).
- Images (pothole / crack): train 749 / 454 (includes blurred copies), val 172 / 110, test 85 / 53
- Model: YOLOv8s-seg, COCO pretrained. Trained on Colab T4.
- Epochs: 80 (maximum reached; early stopping with patience 20 did not trigger)
- Augmentation: horizontal flip, mosaic, brightness/saturation, scale, small rotation, motion blur on about 25% of train images

| Class | Test mask mAP@50 | Test mask mAP@50-95 |
|---|---|---|
| pothole | 0.744 | 0.399 |
| crack | 0.620 | 0.293 |

- Why cracks score lower: they are thin, so small mask errors reduce overlap a lot; there are also fewer crack images.
- Limits: DeepCrack is close-up imagery. The two pothole sources may share some photos, so the pothole score may be slightly optimistic.
- App FPS: to be measured on the deployed server.
