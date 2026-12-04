"""
Task II: categorical Naive Bayes on the laptop data.

For each test row this prints the prior, every conditional-probability factor,
both unnormalized class scores, and the predicted class. It then prints
accuracy, precision, and recall with YES as the positive class.
"""

from common import load_laptops

FEATURES = ["Manufacturer", "RAM", "CAPACITY", "WARRANTY", "BATTERY", "COST"]


def rows_with(rows, column, value):
    """Return the rows where the column equals the value."""
    matches = []
    for row in rows:
        if row[column] == value:
            matches.append(row)
    return matches


def class_score(test_row, class_rows, total_rows, label):
    """Print and return P(label) times P(feature value | label) for each feature."""
    prior_text = f"{len(class_rows)}/{total_rows}"
    score = len(class_rows) / total_rows

    factor_texts = []
    for feature in FEATURES:
        count = len(rows_with(class_rows, feature, test_row[feature]))
        factor_texts.append(f"{count}/{len(class_rows)}")
        score = score * count / len(class_rows)

    print(f"  {label:<3}  prior {prior_text}  factors {', '.join(factor_texts)}")
    print(f"       score = {score:.3e}")
    return score


def main():
    train, test = load_laptops()
    yes_rows = rows_with(train, "BUY", "YES")
    no_rows = rows_with(train, "BUY", "NO")

    print(f"P(YES) = {len(yes_rows)}/{len(train)}")
    print(f"P(NO)  = {len(no_rows)}/{len(train)}")
    print("Factor order: " + ", ".join(FEATURES))

    actual_labels = []
    predicted_labels = []
    for number, row in enumerate(test, start=1):
        values = ", ".join(row[feature] for feature in FEATURES)
        print(f"\nRow {number}: {values}")

        yes_score = class_score(row, yes_rows, len(train), "YES")
        no_score = class_score(row, no_rows, len(train), "NO")

        if yes_score > no_score:
            prediction = "YES"
        else:
            prediction = "NO"
        print(f"  predicted {prediction}, actual {row['BUY']}")

        actual_labels.append(row["BUY"])
        predicted_labels.append(prediction)

    # Count the four outcomes with YES as the positive class.
    tp = fp = fn = tn = 0
    for actual, predicted in zip(actual_labels, predicted_labels):
        if actual == "YES" and predicted == "YES":
            tp += 1
        elif actual == "NO" and predicted == "YES":
            fp += 1
        elif actual == "YES" and predicted == "NO":
            fn += 1
        else:
            tn += 1

    print(f"\nTP = {tp}, FP = {fp}, FN = {fn}, TN = {tn}")
    print(f"Accuracy  = {tp + tn}/{len(test)} = {(tp + tn) / len(test):.4f}")
    print(f"Precision = {tp}/{tp + fp} = {tp / (tp + fp):.4f}")
    print(f"Recall    = {tp}/{tp + fn} = {tp / (tp + fn):.4f}")


if __name__ == "__main__":
    main()
