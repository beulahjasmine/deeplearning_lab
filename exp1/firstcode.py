import torch
import numpy as np
from networkx.convert_matrix import from_numpy_array

data = [[1,2],[2,4]]
print(data)
print(type(data))

tensor_data = torch.tensor(data)
print(tensor_data)
print(type(tensor_data))

numpy_data = np.array(data)
print(numpy_data)
print(type(numpy_data))


from_numpy_array = torch.from_numpy(numpy_data)
print(from_numpy_array)


tensor_data = torch.tensor([1,2,30], dtype=torch.float32)
print(tensor_data)



random_number = torch.rand(10)
print(random_number)

if torch.cuda.is_available():
    print("CUDA is available")
    # Move random_number tensor to GPU
    random_number = random_number.cuda()
    print(f"Random number tensor device: {random_number.device}")
else:
    print("CUDA is not available")