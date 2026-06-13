from src.tokenizer import Tokenizer
from pathlib import Path

def test_tokenizer():
    data_path = Path(__file__).parent / '../data/full_scripts.txt'
    with open(data_path, 'rb') as f:
        train_text = f.read().decode('utf-8', errors='replace')
    
    tokenizer = Tokenizer(n_vocab=3000)
    tokenizer.train(train_text)

    test_text = "Ross and Rachel were on a break. Joey doesn't share food! Phoebe's smelly cat. Chandler and Monica got married."
    print('=' * 80)
    print(f"Test text: {test_text}")

    print('=' * 80)
    encoded = tokenizer.encode(test_text)
    print(f"Encoded: {encoded}")

    print('=' * 80)
    decoded = tokenizer.decode(encoded)
    print(f"Decoded: {decoded}")

    print('=' * 80)
    tokenized_text = tokenizer.show_text_tokenization(test_text)
    print(f"Tokenized text: {tokenized_text}")

    # Test saving the tokenizer's merge dictionary
    merge_dict_path = Path(__file__).parent / '../artifacts/merge_dict.json'
    tokenizer.save_tokenizer(merge_dict_path)

    # Test loading the tokenizer's merge dictionary
    new_tokenizer = Tokenizer(n_vocab=3000, merge_dict_path=merge_dict_path)

    print('=' * 80)
    new_encoded = new_tokenizer.encode(test_text)
    print(f"New Encoded: {new_encoded}")

    print('=' * 80)
    new_decoded = new_tokenizer.decode(new_encoded)
    print(f"New Decoded: {new_decoded}")

    # Test error handling for inconsistent merge dictionary with n_vocab
    print('=' * 80)
    try:
        invalid_tokenizer = Tokenizer(n_vocab=300, merge_dict_path=merge_dict_path)
    except ValueError as e:
        print(f"Caught expected exception: {e}")
    print('=' * 80)


if __name__ == "__main__":
    test_tokenizer()

    # Run test with: python -m tests.test_tokenizer
