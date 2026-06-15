lstm_accuracy = 0.3034
transformer_accuracy = 0.2974

print("\nMODEL COMPARISON")
print("=" * 40)

print(
    f"LSTM Accuracy       : "
    f"{lstm_accuracy:.4f}"
)

print(
    f"Transformer Accuracy: "
    f"{transformer_accuracy:.4f}"
)

print()

if lstm_accuracy > transformer_accuracy:

    print(
        "Best Model: LSTM"
    )

else:

    print(
        "Best Model: Transformer"
    )