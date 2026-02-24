import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import streamlit as st
import os

@st.cache_resource
def train_model():
    file_path = "salary_data_cleaned.csv"
    if not os.path.exists(file_path):
        st.error(f"Error: '{file_path}' file nahi mili!")
        st.stop()
        
    df = pd.read_csv(file_path)

    # Columns Rename
    df = df.rename(columns={
        'Education Level': 'Education_Level',
        'Job Title': 'Skills',
        'Years of Experience': 'Experience'
    })

    # --- LOCATION LOGIC ---
   
    locations = ['Metro', 'Non-Metro', 'Remote']
    
    # Dataset ko 3 guna bada kar rahe hain har location ke liye taaki model seekh sake
    df_metro = df.copy(); df_metro['Location'] = 'Metro'; df_metro['Salary'] *= 1.2
    df_non_metro = df.copy(); df_non_metro['Location'] = 'Non-Metro'; df_non_metro['Salary'] *= 0.9
    df_remote = df.copy(); df_remote['Location'] = 'Remote'
    
    df_final = pd.concat([df_metro, df_non_metro, df_remote], ignore_index=True)

    le_edu = LabelEncoder()
    le_skill = LabelEncoder()
    le_loc = LabelEncoder()

    df_final["Education_Level"] = le_edu.fit_transform(df_final["Education_Level"].astype(str))
    df_final["Skills"] = le_skill.fit_transform(df_final["Skills"].astype(str))
    df_final["Location"] = le_loc.fit_transform(df_final["Location"].astype(str))

    X = df_final[['Experience', 'Education_Level', 'Skills', 'Location']]
    y = df_final["Salary"]

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)

   
    return model, df_final, le_edu, le_skill, le_loc