import matplotlib.pyplot as plt
import pandas as pd
from sklearn import datasets

data=datasets.load_wine()
X=data.data
y=data.target
df=pd.DataFrame(X,columns=data.feature_names)
df['WineClass']=y

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

sc=StandardScaler()
X=sc.fit_transform(X)

wss=[]
for i in range(1,11):
    kmeans=KMeans(n_clusters=i,init='k-means++',random_state=42)
    kmeans.fit(X)
    wss.append(kmeans.inertia_)
plt.plot(range(1,11),wss)
plt.title("Elbow Method")
plt.xlabel("No. of clusters")
plt.ylabel("wss")
#plt.show()

k_means=KMeans(n_clusters=3,init='k-means++',n_init=10,max_iter=360)
k_means.fit(X)
labels=k_means.labels_
print(f"Accuracy : {accuracy_score(labels,y)}")