
# STEP 1: INSPECT THE SAVED HMM MODEL

import pickle
import os

MODEL_PATH = "wic_final_hmm_model.pkl"

print("=" * 60)
print("HMM MODEL INSPECTION")
print("=" * 60)

print("File exists:", os.path.exists(MODEL_PATH))

with open(MODEL_PATH, "rb") as f:
    final_model = pickle.load(f)

print("\nMODEL TYPE:")
print(type(final_model))

print("\nMODEL CONTENTS:")

if isinstance(final_model, dict):

    for key, value in final_model.items():

        print("\nKey:", key)
        print("Type:", type(value).__name__)

        if isinstance(value, dict):
            print("Number of entries:", len(value))
            print("First 5 keys:", list(value.keys())[:5])

        elif isinstance(value, (list, tuple, set)):
            print("Number of elements:", len(value))
            print("First 5 values:", list(value)[:5])

        else:
            print("Value:", repr(value)[:200])
