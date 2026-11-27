"""Exécution en ligne de commande du pipeline Adult Income."""
import argparse
from model_pipeline import (
    prepare_data, train_model, evaluate_model, save_model, load_model
)


def main():
    parser = argparse.ArgumentParser(description='Pipeline de classification Adult Income')
    parser.add_argument('--model-path', default='adult_income_model.joblib')
    parser.add_argument('--load', action='store_true', help='Charger un modèle existant')
    args = parser.parse_args()

    X_train, X_test, y_train, y_test = prepare_data()
    print(f'Train : {X_train.shape} | Test : {X_test.shape}')
    if args.load:
        model = load_model(args.model_path)
        print('Modèle rechargé')
    else:
        model = train_model(X_train, y_train)
        save_model(model, args.model_path)
    evaluate_model(model, X_test, y_test)


if __name__ == '__main__':
    main()
