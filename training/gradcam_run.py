import argparse
import os
import cv2
import yaml
import torch
import numpy as np
from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

from detectors import DETECTOR
from utils.gradcam_bridge import DeepfakeBenchWrapper, get_target_layers


def parse_args():
    parser = argparse.ArgumentParser(description='Grad-CAM per DeepfakeBench')
    parser.add_argument('--detector_path', type=str, required=True,
                        help='Percorso al file .yaml del detector (es. ./training/config/detector/xception.yaml)')
    parser.add_argument('--weights_path', type=str, required=True,
                        help='Percorso al checkpoint .pth (es. ./training/weights/xception_best.pth)')
    parser.add_argument('--image_path', type=str, required=True,
                        help='Percorso al volto croppato')
    parser.add_argument('--output_path', type=str, default='/app/results/gradcam_out.png',
                        help='Percorso di salvataggio della heatmap')
    parser.add_argument('--target_class', type=int, default=1,
                        help='1 = Fake, 0 = Real')
    return parser.parse_args()


def add_score_footer(bgr_img, prob_fake, model_name):
    """Aggiunge una barra inferiore senza coprire l'immagine e stampa lo score."""
    footer_h = 36
    # Aggiunge bordo nero sotto l'immagine
    canvas = cv2.copyMakeBorder(
        bgr_img, top=0, bottom=footer_h, left=0, right=0,
        borderType=cv2.BORDER_CONSTANT, value=(20, 20, 20)
    )

    pred_label = "FAKE" if prob_fake >= 0.5 else "REAL"
    # Rosso (BGR) se predetto FAKE, Verde se predetto REAL
    text_color = (80, 80, 255) if prob_fake >= 0.5 else (80, 220, 80)

    text = f"{model_name} | {pred_label} ({prob_fake:.4f})"
    h, w, _ = canvas.shape

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.52
    thickness = 1
    (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)

    # Centra il testo orizzontalmente nel footer
    x = max(6, (w - text_w) // 2)
    y = h - (footer_h - text_h) // 2

    cv2.putText(canvas, text, (x, y), font, font_scale, text_color, thickness, cv2.LINE_AA)
    return canvas


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 1. Carica configurazione YAML del detector
    with open(args.detector_path, 'r') as f:
        config = yaml.safe_load(f)

    test_cfg_path = '/app/training/config/test_config.yaml'
    if os.path.exists(test_cfg_path):
        with open(test_cfg_path, 'r') as f:
            base_cfg = yaml.safe_load(f)
        base_cfg.update(config)
        config = base_cfg

    model_name = config['model_name']

    # 2. Istanzia il detector e carica i pesi
    if model_name not in DETECTOR.data:
        raise KeyError(f"'{model_name}' non trovato in DETECTOR. Disponibili: {list(DETECTOR.data.keys())}")

    base_model = DETECTOR[model_name](config).to(device)

    ckpt = torch.load(args.weights_path, map_location=device)
    state_dict = {k.replace('module.', ''): v for k, v in ckpt.items()}
    base_model.load_state_dict(state_dict, strict=False)
    base_model.eval()

    for param in base_model.parameters():
        param.requires_grad = True

    # 3. Wrappa il modello e aggancia i layer target
    wrapped_model = DeepfakeBenchWrapper(base_model)
    target_layers = get_target_layers(wrapped_model, detector_name=model_name)

    # 4. Preprocessing immagine
    res = config.get('resolution', 256)
    mean = config.get('mean', [0.5, 0.5, 0.5])
    std = config.get('std', [0.5, 0.5, 0.5])

    bgr_img = cv2.imread(args.image_path)
    if bgr_img is None:
        raise FileNotFoundError(f"Immagine non trovata: {args.image_path}")

    rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    rgb_img = cv2.resize(rgb_img, (res, res))
    rgb_float = np.float32(rgb_img) / 255.0

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    input_tensor = transform(rgb_img).unsqueeze(0).to(device)

    # 5. Calcolo score di predizione (probabilità classe Fake = indice 1)
    with torch.no_grad():
        logits = wrapped_model(input_tensor)
        prob_fake = torch.softmax(logits, dim=1)[0, 1].item()

    # 6. Calcolo Grad-CAM
    targets = [ClassifierOutputTarget(args.target_class)]
    with GradCAM(model=wrapped_model, target_layers=target_layers) as cam:
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0, :]
        visualization = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)

    # 7. Aggiunta footer con score e salvataggio
    out_bgr = cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR)
    out_with_score = add_score_footer(out_bgr, prob_fake, model_name)

    os.makedirs(os.path.dirname(args.output_path) or '.', exist_ok=True)
    cv2.imwrite(args.output_path, out_with_score)
    print(f"[{model_name}] P(Fake): {prob_fake:.4f} -> Salvato in: {args.output_path}")


if __name__ == '__main__':
    main()