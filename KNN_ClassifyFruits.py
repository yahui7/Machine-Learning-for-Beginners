# Step 1: Prepare data (run this first!)  
import numpy as np  

# Known fruits (features: [weight in grams, color (0=red, 1=orange)])  
# Labels: 0 = apple, 1 = orange  
X = np.array([[150, 0], [160, 0], [140, 1], [170, 1], [155, 0]])  

# Corresponding labels for the known fruits  
y = np.array([0, 0, 1, 1, 0])  

# The new fruit we want to classify: [weight=158g, color=red (0)]  
new_fruit = np.array([[158, 0]])  


# Step 2: Import KNN tool (no need to code from scratch!)  
from sklearn.neighbors import KNeighborsClassifier  

# Create a KNN model: n_neighbors=3 means "ask 3 closest neighbors"  
knn = KNeighborsClassifier(n_neighbors=3)  


# Step 3: Train the model with our known data  
# "fit" = let the model learn patterns from the known fruits  
knn.fit(X, y)  


# Step 4: Predict the new fruit's type  
prediction = knn.predict(new_fruit)  

# Print the result (map numbers to fruit names)  
print("It's a", "apple" if prediction[0] == 0 else "orange")  


# Step 5: Visualize to see why (optional but helpful!)  
import matplotlib.pyplot as plt  

# Plot known fruits: red = apples, blue = oranges  
plt.scatter(X[:, 0], X[:, 1], c=y, cmap='bwr', label='Known Fruits')  

# Highlight the new fruit in green  
plt.scatter(new_fruit[0, 0], new_fruit[0, 1], c='green', s=100, label='New Fruit')  

# Add labels and legend to make it clear  
plt.xlabel('Weight (grams)')  
plt.ylabel('Color (0=Red, 1=Orange)')  
plt.legend()  
plt.show()  