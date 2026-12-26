"""Copy Day 19 mvtec_model.npz beside this file.
Run python practical.py [path/to/bottle] or python -m streamlit run practical.py.
Install torch torchvision numpy scikit-learn streamlit pillow.
"""
from pathlib import Path
import sys
import numpy as np
import torch
from PIL import Image
import streamlit as st
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.transforms import Compose, Resize, ToTensor, Normalize


def extractor():
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval()
    trunk = torch.nn.Sequential(*list(net.children())[:6])
    transform = Compose([Resize((224, 224)), ToTensor(),
                         Normalize([.485, .456, .406], [.229, .224, .225])])

    @torch.inference_mode()
    def encode(images):
        low = trunk(torch.stack([transform(im.convert('RGB')) for im in images]))
        high = net.layer3(low)
        low = torch.nn.functional.avg_pool2d(low, 3, 2, 1)
        high = torch.nn.functional.avg_pool2d(high, 3, 1, 1)
        features = torch.cat([torch.nn.functional.normalize(t, dim=1) for t in (low, high)], 1)
        return features.flatten(2).transpose(1, 2).contiguous().numpy()
    return encode


def score(images, reference):
    # Compare each grid cell to the same location across aligned good examples.
    similarity = np.einsum('npc,rpc->npr', images, reference, optimize=True)
    distances = 1 - similarity.max(axis=2) / 2
    return np.partition(distances, -3, axis=1)[:, -3:].mean(axis=1)


def verify(root, data):
    encode = extractor()
    reference = data['reference']
    # Read pixels independently from the stored scores and compare all test predictions.
    for start in range(0, 83, 8):
        names = data['names'][start:start+8]
        images = []
        for name in names:
            path = (root / name).resolve()
            if not path.is_relative_to((root / 'test').resolve()):
                raise ValueError('Unexpected test image path')
            with Image.open(path) as im:
                images.append(im.convert('RGB'))
        actual = score(encode(images), reference)
        np.testing.assert_allclose(actual, data['scores'][start:start+8], atol=2e-6)
    print('Rechecked 83 image scores')


def main():
    torch.set_num_threads(2)
    data = np.load(Path(__file__).with_name('mvtec_model.npz'), allow_pickle=False)
    threshold = float(data['threshold'])
    truth, scores = data['truth'], data['scores']
    assert len(scores) == len(truth) == 83 and truth.sum() == 63
    predicted = scores > threshold
    matrix = confusion_matrix(truth, predicted)
    report = classification_report(truth, predicted, target_names=['Good','Anomaly'], zero_division=0)
    auc = roc_auc_score(truth, scores)
    if not st.runtime.exists():
        print('MVTec AD glass bottle test set', matrix, report, 'ROC AUC', auc, sep='\n')
        if len(sys.argv)>1:
            verify(Path(sys.argv[1]), data)
        return
    st.title('Glass bottle defect detection')
    st.caption('MVTec AD • 83 test images • good-only reference and calibration')
    st.metric('Test ROC AUC', f'{auc:.3f}')
    st.code(report)
    st.write('Rows show truth, columns show predictions. Good comes first.')
    st.table(matrix)
    st.write(f'Anomaly threshold {threshold:.6f}. Higher distances indicate less similarity to good examples.')
    st.info('Use matching top-down images. Test results do not guarantee performance on other cameras or products.')
    file = st.file_uploader('Inspect an image', type=['png','jpg','jpeg'])
    if file:
        with Image.open(file) as image:
            st.image(image, width=250)
            value = float(score(extractor()([image]), data['reference'])[0])
        st.metric('Anomaly distance', f'{value:.6f}')
        st.write('Anomaly' if value > threshold else 'Good')


if __name__ == '__main__':
    main()
