import json
import os

def convert_json_to_yolo(json_folder, txt_folder):
    # 确保输出文件夹存在
    if not os.path.exists(txt_folder):
        os.makedirs(txt_folder)

    # 获取文件夹中所有 JSON 文件
    json_files = [f for f in os.listdir(json_folder) if f.endswith('.json')]

    for json_file in json_files:
        json_path = os.path.join(json_folder, json_file)
        txt_path = os.path.join(txt_folder, json_file.replace('.json', '.txt'))

        # 读取 JSON 文件
        with open(json_path, 'r') as f:
            data = json.load(f)

        # 获取图片宽度和高度
        image_width = data.get('imageWidth', 640)
        image_height = data.get('imageHeight', 640)

        # 打开对应的 TXT 文件
        with open(txt_path, 'w') as txt_file:
            for shape in data['shapes']:
                label = shape['label']
                points = shape['points']

                # 类别名称到索引的映射
                class_index = -1  # 初始化为无效值
                if label == 'Redleft':
                    class_index = 0
                elif label == 'Redgo':
                    class_index = 1
                elif label == 'Redright':
                    class_index = 2
                elif label == 'greenleft':
                    class_index = 3
                elif label == 'greengo':
                    class_index = 4
                elif label == 'greenright':
                    class_index = 5
                elif label == 'yellowleft':
                    class_index = 6
                elif label == 'yellowgo':
                    class_index = 7
                elif label == 'yellowright':
                    class_index = 8

                # 检查是否为有效类别
                if class_index == -1:
                    print(f"Warning: Unknown label '{label}' in file {json_file}. Skipping this annotation.")
                    continue

                # 获取矩形的坐标
                x1, y1 = points[0]
                x2, y2 = points[1]

                # 计算中心点和宽高
                x_center = (x1 + x2) / 2.0 / image_width
                y_center = (y1 + y2) / 2.0 / image_height
                width = abs(x2 - x1) / image_width
                height = abs(y2 - y1) / image_height

                # 写入 YOLO 格式
                txt_file.write(f"{class_index} {x_center:.8f} {y_center:.8f} {width:.8f} {height:.8f}\n")

        print(f"Converted {json_file} to {txt_path}")

# 输入和输出文件夹路径
json_folder = 'D:\\Desktop\\YXL\\json'  # 替换为你的 JSON 文件夹路径
txt_folder = 'D:\\Desktop\\YXL\\txt'    # 替换为你的 TXT 文件夹路径

convert_json_to_yolo(json_folder, txt_folder)