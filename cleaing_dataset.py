import pandas as pd
import numpy as np
import json
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import tensorflow as tf
from pathlib import Path

train = pd.read_csv(r"./datasets/trainingData.csv")
val = pd.read_csv(r"./datasets/validationData.csv")

#wap columns are the features
wap_cols = [c for c in train.columns if c.startswith("WAP")]
X_train_raw = train[wap_cols].copy()
X_val_raw = val[wap_cols].copy()

#Labels 
y_building_train = train["BUILDINGID"].to_numpy()
y_floor_train = train["FLOOR"].to_numpy()

# print(X_train_raw.shape)
# print(X_train_raw.iloc[0, :10])

def preprocess_wap_matrix_numpy(X_df):
    arr = X_df.to_numpy()
    arr = np.where(arr == 100, -105, arr)
    arr = np.clip(arr, -105, 0)
    arr = arr.astype(np.float32)
    arr = (arr + 105.0) / 105.0
    return arr

""" 2.1 missing values filling and clipping """
def fix_missing_and_clip(X):
    # X is a pandas DataFrame of WAP columns
    X = X.replace(100, -105)
    X = X.clip(lower=-105, upper=0) #make sure the rssi is only between -105 and 0
    return X

# tmp = fix_missing_and_clip(X_train_raw)
# print(tmp.min().min(), tmp.max().max())

""" 2.2 Normalization to [0, 1]"""
#-105 becomes 0 and 0 becomes 1 --> so 0 means output is 1 (strongest possible)
def normalize_0_1(X):
    #make floats for neural nets, and keep memory smaller with float32
    return ((X + 105) / 105).astype(np.float32) #the shifting is done in the first part 

# tmp = normalize_0_1(fix_missing_and_clip(X_train_raw))
# print(tmp.min().min(), tmp.max().max()) #0.0 and 1.0

""" 2.3 Feature selection: shrink 520 """
seen_counts = (X_train_raw != 100).sum(axis=0)
top64_cols = seen_counts.sort_values(ascending=False).head(64).index.tolist() #ascending=False --> largest to smallest, .index --> gets the column names of top 64 

def apply_feature_selection(X, selected_cols):
    return X[selected_cols].copy()

X_train_64 = apply_feature_selection(X_train_raw, top64_cols)
X_val_64 = apply_feature_selection(X_val_raw, top64_cols)

#Apply the same preprocessing spec
X_train_final = normalize_0_1(fix_missing_and_clip(X_train_64))
X_val_final = normalize_0_1(fix_missing_and_clip(X_val_64))

with open("top64_waps.json", "w") as f:
    json.dump(top64_cols, f, indent=2)

""" Pick the labels """
y_train_final = train["BUILDINGID"].to_numpy() #conver the pandas dataframes in to numpy for better calculations
y_val_final = val["BUILDINGID"].to_numpy()

# print(np.unique(y_train))) --> get the unique building ids without any duplicates

model = LogisticRegression(max_iter=100, solver="saga")
model.fit(X_train_final, y_train_final)

pred = model.predict(X_val_final)
acc = accuracy_score(y_val_final, pred)

# print(acc, model.n_iter_) --> model.n_iter shows how many optimization iterations the solver actually used during fit() in this case it was around 24-26 and that means even with max_iter of 50 or 2000 the needed values is well below 

""" Encode combined labels"""
y_train_combo = (train["BUILDINGID"] * 10 + train["FLOOR"]).astype(int).to_numpy()
y_val_combo = (val["BUILDINGID"] * 10 + val["FLOOR"]).astype(int).to_numpy()

# print(y_train_combo.shape)
classes = np.unique(y_train_combo).astype(int)

"""Map to 0...K-1 (Important for neural nets)"""
#neural nets usually want class labels as 0,1,2,...,K-1 not arbitrary numbers like 23, 41 etc, now the K=13
label_to_id = {lab: i for i, lab in enumerate(classes)} #a dictionary of label_name and its index(class id) 0->0, 1->1,..., 24->12
id_to_label = {i: lab for lab, i in label_to_id.items()} #after prediction we want to convert back to the original meaning of the data

y_train_id = np.array([label_to_id[x] for x in y_train_combo], dtype=np.int32)
y_val_id = np.array([label_to_id[x] for x in y_val_combo], dtype=np.int32)

""" Train + evaluate Logistic Regression """
lr = LogisticRegression(max_iter=2000, solver="saga", random_state=0)
lr.fit(X_train_final, y_train_id)

pred = lr.predict(X_val_final)
# print("Validation", accuracy_score(y_val_id, pred))

""" Tiny MLP in Keras """
num_classes = len(classes)

#building the model architecture
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(64,)), 
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(num_classes, activation="softmax")
])

#choose how training works
model.compile(
    optimizer = "adam",
    loss = tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics = ["accuracy"]
)

#training the network
model.fit(
    X_train_final, y_train_id,
    validation_data = (X_val_final, y_val_id),
    epochs = 20, #the model sees the entire training set 20 times
    batch_size = 128
)

val_loss, val_acc = model.evaluate(X_val_final, y_val_id, verbose=0)
# print("Keras val acc:", val_acc)

Xrep = X_train_final.to_numpy(dtype=np.float32)

print("Global min/max:", Xrep.min(), Xrep.max())

nonzero_per_row = (Xrep != 0).sum(axis=1)
print("All-zero rows:", np.mean(nonzero_per_row == 0))
print("Median nonzeros per row:", np.median(nonzero_per_row))
print("Example nonzeros first 10 rows:", nonzero_per_row[:10])

""" Int 8 quantization """

def rep_data():
    # convert once for speed (DataFrame -> ndarray)
    Xrep = X_train_final.to_numpy(dtype=np.float32)

    # Use upto 2000 samples for calibration
    n = min(len(Xrep), 2000) #we dont need all the samples like 19,000 rows 2000 is enough
    for i in range(n):
        #yield a list of inputs (one input tensor), each shaped (1, 64)
        yield [Xrep[i].reshape(1, 64)]

# g = rep_data()
# sample = next(g)[0]
# print("rep sample shape:", sample.shape, "dtype:", sample.dtype,
#       "min/max:", sample.min(), sample.max())

""" Convert to fully-int8 TFLite """
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = rep_data
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8 # this is set to in8 so no float32 values as input will be accepted here
converter.inference_output_type = tf.int8

tflite_int8 = converter.convert()

tflite_path = Path(__file__).with_name("uji_mlp_int8.tflite")

with open(tflite_path, "wb") as f:
    f.write(tflite_int8)

""" Dekstop sanity check (optional but strongly recommended) """
interpreter = tf.lite.Interpreter(model_path=str(tflite_path)) #create a TFLite interpreter object
interpreter.allocate_tensors() #allocate memory for tensors
inp = interpreter.get_input_details()[0] #our model has one input (WAP) this returns a list describing the model's inputs.
out = interpreter.get_output_details()[0] #same for output

scale, zero = inp["quantization"]

def predict_one(x01): #just predict one sample
    xq = np.round(x01 / scale + zero).astype(np.int8).reshape(1, 64) #if scale=0.01 and zero=-128 and a feature is x01=0.50
    """ xq = round(0.50/0.01 - 128) = round(50 - 128) = -78 so the float 0.50 becomes int8 -78"""
    interpreter.set_tensor(inp["index"], xq)
    interpreter.invoke()
    yq = interpreter.get_tensor(out["index"])
    return int(np.argmax(yq))

pred_ids = [predict_one(X_val_final.iloc[i].to_numpy()) for i in range(len(X_val_final))] #collects all class ids into a list
acc_q = (np.array(pred_ids) == y_val_id).mean()
print("Quantized INT8 val acc:", acc_q)

""" Creating a header file """

header_path = Path(__file__).with_name("uji_mlp_int8_model.h")
data = tflite_path.read_bytes()

array_name = "uji_mlp_int8_model"

with open(header_path, "w", encoding="utf-8") as f:
    f.write("#pragma once\n #include <stdint.h>\n\n") #prevents the header from being included multiple times
    f.write(f"const unsigned int uji_mlp_int8_model_len = {len(data)};\n")
    f.write("const unsigned char uji_mlp_int8_model[] = {") #will hold the model bytes in flash memory
    f.write(",".join(str(b) for b in data)) #writes every byte as a decimal number
    f.write("};\n")
print("Wrote uji_mlp_int8_model.h")

""" 
What the outout would look like the header would contain:
    #pragma once
    #include <stdint.h>

    const unsigned int uji_mlp_int8_model_len = 3;
    const unsigned char uji_mlp_int8_model[] = {1,2,255};
"""

