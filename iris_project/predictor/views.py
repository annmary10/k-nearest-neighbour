from django.shortcuts import render
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

# Load dataset
data = pd.read_csv("predictor/iris.csv")

X = data[['sepal_length','sepal_width','petal_length','petal_width']]
y = data['species']

# Train model
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X,y)


def index(request):

    prediction = None

    if request.method == "POST":

        sepal_length = float(request.POST.get('sepal_length'))
        sepal_width = float(request.POST.get('sepal_width'))
        petal_length = float(request.POST.get('petal_length'))
        petal_width = float(request.POST.get('petal_width'))

        input_data = [[sepal_length,sepal_width,petal_length,petal_width]]

        prediction = model.predict(input_data)[0]

    return render(request,'index.html',{'prediction':prediction})