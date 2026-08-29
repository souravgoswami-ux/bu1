import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler , OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import streamlit as st
from sklearn.metrics import classification_report , confusion_matrix , accuracy_score
from sklearn.datasets import load_breast_cancer

dt=load_breast_cancer()
print(dt.keys())
df=pd.DataFrame(np.c_[dt.data,dt.target],columns=list(dt.feature_names)+["output"])
print(df)