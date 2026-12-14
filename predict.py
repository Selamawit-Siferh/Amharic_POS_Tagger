import pickle

with open("wic_final_hmm_model.pkl", "rb") as f:
    final_model = pickle.load(f)

print("MODEL TYPE:")
print(type(final_model))

print("\nMODEL KEYS:")
if isinstance(final_model, dict):
    print(list(final_model.keys()))
else:
    print("Model is not a dictionary.")

print("\nVITERBI FUNCTION:")
print(predict_viterbi)