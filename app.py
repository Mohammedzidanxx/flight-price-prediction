import streamlit as st
import joblib
import numpy as np

# تحميل الموديل
model = joblib.load("gbr_reg.pkl")

st.title("✈️ توقع أسعار تذاكر الطيران")

st.write("من فضلك أدخل بيانات الرحلة:")

# 11 Feature (مثال - عدل الأسماء حسب Notebook عندك)
airline = st.number_input("🛫 Airline (كود شركة الطيران)", value=0)
source = st.number_input("🏙️ Source (مدينة المغادرة)", value=0)
destination = st.number_input("🌍 Destination (مدينة الوصول)", value=0)
total_stops = st.number_input("⏸️ عدد التوقفات", value=0)
day = st.number_input("📅 يوم الرحلة", value=1, min_value=1, max_value=31)
month = st.number_input("🗓️ شهر الرحلة", value=1, min_value=1, max_value=12)
duration = st.number_input("⏱️ مدة الرحلة (بالدقائق)", value=0)
dep_hour = st.number_input("🕑 ساعة المغادرة", value=0, min_value=0, max_value=23)
arr_hour = st.number_input("🕓 ساعة الوصول", value=0, min_value=0, max_value=23)
price_per_km = st.number_input("💲 السعر لكل كم", value=0)
distance = st.number_input("📏 المسافة (كم)", value=0)

if st.button("توقع السعر"):
    input_data = np.array([[airline, source, destination, total_stops, 
                            day, month, duration, dep_hour, arr_hour, 
                            price_per_km, distance]])
    
    prediction = model.predict(input_data)
    
    # تحويل للعدد الصحيح (من غير كسور عشرية)
    price = int(round(prediction[0]))
    
    st.success(f"💰 السعر المتوقع للتذكرة: {price} جنيه")
