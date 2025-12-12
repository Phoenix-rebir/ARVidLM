# import timm
# print(timm.list_models('*vit*'))
# print(timm.list_models('*eva*'))

import torch
print(torch.cuda.is_available())  # 应输出 True
print(torch.cuda.device_count())  # 应输出 GPU 数量
print(torch.cuda.get_device_name(0))  # 显示第一个GPU的名称