"""Copy Day 19 demo.npz here. Run python practical.py or python -m streamlit run practical.py.
Install numpy scikit-learn torch torchvision pillow streamlit.
"""
from pathlib import Path
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import streamlit as st

def predict(image,data):
    import torch
    from torchvision.models import resnet18, ResNet18_Weights
    torch.set_num_threads(2)
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval()
    with torch.inference_mode():
        x = model(weights.transforms()(image.convert('RGB')).unsqueeze(0)).numpy()[0]
    logit = x@data['weights'] + data['bias']
    return float(np.exp(-np.logaddexp(0,-logit)))

def main():
    from PIL import Image
    data = np.load(Path(__file__).with_name('demo.npz'),allow_pickle=False)
    threshold = float(data['threshold'])
    labels = data['prob']>=threshold
    report = classification_report(data['truth'],labels,target_names=['Good','Anomaly'],zero_division=0)
    matrix = confusion_matrix(data['truth'],labels)
    assert matrix.sum()==len(labels)
    if not st.runtime.exists():
        print(data['source'],threshold,matrix,report,sep='\n')
        assert 0<=predict(Image.new('RGB',(256,256),'white'),data)<=1
        return
    st.title('Glass bottle defect detection')
    st.caption(f"Test source: {data['source']} | Threshold: {threshold:.2f}")
    if str(data['source'])=='synthetic sketches':
        st.warning('Synthetic demonstration only. Scores do not measure real inspection performance.')
    st.code(report)
    st.write('Rows are true classes and columns are predictions. Good comes first.')
    st.table(matrix)
    file = st.file_uploader('Inspect a local image',type=['png','jpg','jpeg'])
    if file:
        image = Image.open(file)
        st.image(image,width=250)
        score = predict(image,data)
        st.metric('Anomaly score',f'{score:.3f}')
        st.write('Anomaly' if score>=threshold else 'Good')

if __name__=='__main__':
    main()
