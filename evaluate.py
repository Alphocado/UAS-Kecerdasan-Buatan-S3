# evaluate.py (contoh)
import numpy as np, json, matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from prototype_gesture_ai import load_dataset  # asumsi fungsi tersedia

X, y_cat, labels_map = load_dataset()
y_true = np.argmax(y_cat, axis=1)
model = tf.keras.models.load_model('model.h5')           # atau model_from_sibi.h5
y_pred = np.argmax(model.predict(X), axis=1)

labels = [k for k,v in sorted(labels_map.items(), key=lambda x:x[1])]
print(classification_report(y_true, y_pred, target_names=labels))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8,6))
plt.imshow(cm, cmap='Blues')
plt.title('Confusion Matrix')
plt.colorbar()
plt.xlabel('Predicted'); plt.ylabel('True')
plt.xticks(range(len(labels)), labels, rotation=90)
plt.yticks(range(len(labels)), labels)
plt.tight_layout(); plt.savefig('confusion_matrix.png')
