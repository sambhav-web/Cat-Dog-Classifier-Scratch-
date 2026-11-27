import streamlit as st
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
model=load_model('dogs_vs_cats.keras')
def judge(image):
  img=Image.open(image)
  img=img.resize((256,256))
  img=np.array(img)
  img=img/255
  img=img.reshape(1,256,256,3)
  pred=model.predict(img)
  if pred<0.5:
    return ("Cat")
  else:
    return ("Dog")
st.title("Cat Dog Classifier")
st.info("**Note:** This is a model trained from scratch to classify dogs and cats images.")
image=st.file_uploader("Upload the image:",['jpg','png','jpeg','JPG','JPEG','PNG'])
if image:
  st.image(image,width=250)
  st.success("Prediction:"+judge(image))