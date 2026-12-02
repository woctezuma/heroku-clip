import streamlit as st
from model_utils import predict_class
from image_utils import resize_image
from PIL import Image as pil_image


def imagenet_example(input_image):
    predictions = predict_class(input_image, topk=5)
    formatted_predictions = "\n".join(
        f"{i}) {label} ({prob:.1%})"
        for i, (label, prob) in enumerate(predictions, start=1)
    )
    st.text("ImageNet labels:\n{}\n".format(formatted_predictions))

    return


if __name__ == "__main__":
    st.title("Predict top-5 ImageNet labels with OpenAI's CLIP.")

    uploaded_file = st.file_uploader(
        "Choose an image...", type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        input_image = pil_image.open(uploaded_file)
        input_image = resize_image(input_image, target_size=[224, 224])
        st.image(input_image, caption="Query image")

        with st.spinner("Classifying..."):
            imagenet_example(input_image)
