import random
from collections import defaultdict
import numpy as np

class batch_selector():
    def __init__(self, enabled_layers, input, output, train_len, valid_len):
        self.enabled_layers = enabled_layers[()]
        self.input = input[()]
        self.output = output[()]
        self.train_len = train_len
        self.valid_len = valid_len

        self.reset_data()

    def generate_index_blocks(self, data, batch_size):
        # Step 1: Group indices by value
        value_to_indices = defaultdict(list)
        for i, val in enumerate(data):
            value_to_indices[int(''.join(str(int(b)) for b in val), 2)].append(i)

        # Step 2: Shuffle each group
        for indices in value_to_indices.values():
            random.shuffle(indices)

        # Step 3: Create blocks of size `block_size`
        blocks = []
        for val, indices in value_to_indices.items():
            if len(indices) % batch_size != 0:
                raise ValueError(f"Value {[bool(int(b)) for b in f"{val:04b}"]} does not have a multiple of block_size ({batch_size})")
            for i in range(0, len(indices), batch_size):
                blocks.append(np.sort(indices[i:i+batch_size]))

        # Step 4: Shuffle all blocks
        random.shuffle(blocks)

        # Step 5: Flatten list of blocks
        final_indices = [idx for block in blocks for idx in block]
        return final_indices

    def reset_data(self):
        self.train_order = np.arange(0, self.train_len)
        self.valid_order = np.arange(self.train_len, self.train_len + self.valid_len)

    def scramble_data(self, batch_size):
        if batch_size == 1:
            random.shuffle(self.train_order)
            random.shuffle(self.valid_order)
        else:
            self.train_order = self.generate_index_blocks(self.enabled_layers[:self.train_len], batch_size)
            self.valid_order = self.generate_index_blocks(self.enabled_layers[self.train_len:], batch_size)

    def get_input_train_batch(self, start_index, batch_size):
        return self.input[self.train_order[start_index:start_index+batch_size]]

    def get_input_valid_batch(self, start_index, batch_size):
        return self.input[self.valid_order[start_index:start_index+batch_size]]

    def get_output_train_batch(self, start_index, batch_size):
        return self.output[self.train_order[start_index:start_index+batch_size]]

    def get_output_valid_batch(self, start_index, batch_size):
        return self.output[self.valid_order[start_index:start_index+batch_size]]