# 📧 Spam Email Detection using Machine Learning  

This project is a **Spam Email Classifier** that can detect whether a given email is `spam` or `ham` (not spam).  
It uses **Naive Bayes** and **Support Vector Machine (SVM)** models to classify emails.  

---

## ⚙️ Technologies Used
- Python 🐍  
- Scikit-learn (Machine Learning)  
- Pandas & NumPy (Data Handling)  
- Joblib (Model Saving & Loading)  

---

## 📊 Workflow
1. **Data Collection** – Emails are loaded (spam & ham samples).  
2. **Preprocessing** – Text is cleaned, tokenized, and vectorized using `CountVectorizer`.  
3. **Model Training** – Two ML models are trained:  
   - Naive Bayes  
   - Support Vector Machine (SVM)  
4. **Evaluation** – Models are tested for accuracy, precision, and recall.  
5. **Model Saving** – Trained models are saved for future use.  
6. **Prediction** – Any new email can be tested with the trained models.  

---

## 🧪 Results
✅ Both Naive Bayes & SVM performed well on test data.  
Example predictions:  

- `"Win a brand new car for free!!!"` → **Spam**  
- `"Reminder: your meeting is scheduled at 10 AM tomorrow"` → **Ham**  
- `"Congratulations, you have won 1 crore lottery, click the link now!"` → **Spam**  

---

## 🚀 How to Run the Project
1. Clone this repository:
   ```bash
   git clone https://github.com/your-username/Spam-Email-Detection.git
   cd Spam-Email-Detection/src
