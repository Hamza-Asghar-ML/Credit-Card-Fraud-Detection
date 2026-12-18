# Credit-Card-Fraud-Detection

Fraudulent credit card transactions ko detect karne ke liye ek ML model aur Streamlit app banaya hai, jo *Sparkov* dataset (fraudTrain.csv aur fraudTest.csv) par train kiya gaya hai.

## Dataset aur Problem
Is dataset mein fraud cases bohot kam hain (~0.58% training data mein), isliye sirf accuracy dekhna kaafi nahi hota. Model train karne ke liye RandomForestClassifier (class_weight="balanced") use kiya aur evaluation precision, recall aur F1-score par ki.

## What I Built & Improved
- *v1:* Shuru mein 6 basic features (amt, lat, long, city_pop, merch_lat, merch_long) aur 0.50 threshold ke saath test kiya (0.7725 recall, 0.0474 precision, 0.0893 F1).
- *v2:* Transaction time se hour, day_of_week, is_weekend aur customer se merchant ka Haversine distance_km add kiya, saath hi threshold tune kiya. Is se fraud precision 0.4184 aur F1-score 0.4698 tak aa gaya (0.5357 recall, 0.9953 accuracy).
- *App (app.py):* Streamlit par ek simple interface banaya hai jisme amount, location coordinates, time aur presets daal kar fraud probability check ki ja sakti hai.

## How to Run
1. Packages install karein:
   bash
   pip install -r requirements.txt
   
2. data/ folder mein fraudTrain.csv aur fraudTest.csv rakhein, phir model train karein:
   bash
   python train.py
   
3. App chalayein:
   bash
   streamlit run app.py
   

## Tech Used
- Python, NumPy, Pandas
- scikit-learn, Joblib
- Streamlit

