import numpy  as np 
import pandas as pd 
import matplotlib.pyplot as plt 
from sklearn.model_selection import train_test_split 
from sklearn.neighbors import KNeighborsClassifier 
from sklearn.preprocessing import StandardScaler 
from sklearn.metrics import accuracy_score,confusion_matrix,ConfusionMatrixDisplay
from sklearn.model_selection import cross_val_score
from sklearn.decomposition import PCA

model = KNeighborsClassifier(n_neighbors=5)
pca = PCA(n_components=9)
df=pd.read_csv('gesture_data.csv')
# print(df.isna().sum()) no invalid data
y=df['position']
x=df.drop(columns=['position'])
scaler= StandardScaler()
X_train,X_test,Y_train,Y_test = train_test_split(x,y,test_size=0.2)

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled=scaler.transform(X_test)

X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)
model.fit(X_train_pca,Y_train)

y_pred=model.predict(X_test_pca)
print("the accuracy of this model is : "+str(accuracy_score(Y_test,y_pred)*100)+"%")

cm = confusion_matrix(Y_test,y_pred)
labels = df['position'].unique()
disp=ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=labels)
disp.plot(cmap="Reds")
plt.show()