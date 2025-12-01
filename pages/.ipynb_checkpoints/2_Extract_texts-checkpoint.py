#!/usr/bin/env python
# coding: utf-8

import os
import io
import pytesseract
import pandas as pd
import streamlit as st
from PIL import Image
from pdf2image import convert_from_bytes
from transformers import pipeline

####################################
########## YOUR CODE HERE ##########
####################################
# You will need to download a model
# to implement summarization from 
# HugginFace Hub.
#
# You may want to use following models:
# https://huggingface.co/Falconsai/text_summarization
# https://huggingface.co/knkarthick/MEETING_SUMMARY
# ...or any other you like, but think of 
# the size of the model (<1GB recommended)
#
# Your code may look like this:
#from transformers import pipeline
#with st.spinner('Please wait, application is initializing...'):
#    MODEL_SUM_NAME = '<YOUR_MODEL>'
#    SUMMARIZATOR = pipeline("summarization", model=MODEL_SUM_NAME)
####################################

# page headers and info text
st.set_page_config(
    page_title='OCR and text summarization>', 
    page_icon=':microscope:'
)

st.sidebar.header('Extract and summarize key information from JPG or PDF documents')
st.header('OCR and summarization', divider='rainbow')

def ocr_text(img_file, lang='eng'):
    """
    Takes the text from image.
    
    """
    file_name = img_file.name
    if not file_name.endswith(('.jpg', '.jpeg', '.png', '.pdf')):
        st.error('Please upload only JPG, PNG or PDF files')
        
    if file_name.endswith('.pdf'):
        images = convert_from_bytes(img_file.read(),
                                   fmt = "JPEG",
                                   dpi = 200)
    
        extracted_text = ''
        for img_name in images:
                text_tmp = str(
                    pytesseract.image_to_string(
                        img_name,
                        lang=lang  
                ))
                    
                extracted_text = ' '.join([extracted_text, text_tmp])
    elif file_name.endswith(('.jpg', '.jpeg', '.png')):
        image = Image.open(img_file)
        extracted_text = pytesseract.image_to_string(
                image,
                lang=lang  
            )
    
    return extracted_text

st.markdown(
    f"""
    On this page you may upload a photograph or a PDF file in Engligh.
    The app will recognize the text.
    Then you can create a short summary of the text - a shortened version of an original text that keeps only the most important ideas, key points, and essential information
    """
)
st.divider()
st.write("Select a file to upload - JPG images or PDF documents accepted")
uploaded_file = st.file_uploader('Upload file')
if uploaded_file is not None:
    st.write(f"File type: {uploaded_file.type}")
    extracted_text = ocr_text(uploaded_file)
    st.header("Extracted text")
    st.write(extracted_text)

    st.divider()
    st.header("Text summary")
    with st.spinner('Please wait, application is initializing...'):
        MODEL_SUM_NAME = 'Falconsai/text_summarization'
        SUMMARIZATOR = pipeline("summarization", model=MODEL_SUM_NAME)
        result = SUMMARIZATOR(
            extracted_text,
            max_length=150,   
            min_length=50,  
            do_sample=False 
        )
    

        summary = result[0]['summary_text']
    
        st.write(summary)
####################################
########## YOUR CODE HERE ##########
####################################
# Use example from the class with
# OCR model for text extracting from 
# the image or PDF file.
#
# Do not forget to add text summarization 
# model and display the output to the OCR 
# application's page  
####################################

    