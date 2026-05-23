
import streamlit as st
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load model
model = pickle.load(open('student_model.pkl', 'rb'))

st.set_page_config(page_title='Student Performance Prediction', layout='centered')

st.title('🎓 Student Performance Prediction App')

st.write('Enter student details below:')

study_hours = st.slider('Study Hours', 0, 12, 4)
attendance = st.slider('Attendance Percentage', 0, 100, 75)
previous_marks = st.slider('Previous Marks', 0, 100, 65)
assignments = st.slider('Assignment Score', 0, 100, 70)
participation = st.slider('Participation Score', 0, 100, 60)

if st.button('Predict Performance'):
    input_data = np.array([[study_hours, attendance, previous_marks, assignments, participation]])
    prediction = model.predict(input_data)

    st.success(f'Predicted Performance: {prediction[0]}')

    labels = ['Study Hours', 'Attendance', 'Previous Marks', 'Assignments', 'Participation']
    values = [study_hours, attendance, previous_marks, assignments, participation]

    fig, ax = plt.subplots()
    ax.bar(labels, values)
    plt.xticks(rotation=15)

    st.pyplot(fig)

st.markdown('---')
st.caption('Machine Learning Project using Random Forest Algorithm')
