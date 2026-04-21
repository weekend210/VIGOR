import os
import cv2
import numpy as np
from dataloader import DataLoader
from evaluate_from_npy import gps2distance, Lat_Lng, distance_accuracy

def visualize_and_evaluate(num_visualize=100):
    root_path = r'D:\study_high\检测街景变化\VIGOR\model\same_area'
    load_path = os.path.join(root_path, 'Overall')

    print("Initializing DataLoader...")
    data_loader = DataLoader(same_area=True)
    print("DataLoader initialization finished.")

    print(f"[{load_path}] Loading descriptors...")
    sat_descriptor = np.load(os.path.join(load_path, 'sat_global_descriptor.npy'))
    grd_descriptor = np.load(os.path.join(load_path, 'grd_global_descriptor.npy'))
    
    print(f"[{load_path}] Calculating similarity matrix (this may take a while and consume memory)...")
    similarity = np.matmul(grd_descriptor, np.transpose(sat_descriptor))
    
    print(f"[{load_path}] Calculating argmax...")
    order_list = np.argmax(similarity, axis=1)
    del similarity # Free memory immediately

    delta_list = np.load(os.path.join(load_path, 'delta_same_regression.npy'))
    
    distance_list = []
    print(f"Starting distance calculation and visualization generation for {data_loader.test_data_size} items...")
    
    # Select indices uniformly for visualization to avoid visualizing all tens of thousands of images
    vis_indices = set(np.linspace(0, data_loader.test_data_size - 1, num_visualize, dtype=int))
    vis_save_dir = "visualizations_ours"
    if not os.path.exists(vis_save_dir):
        os.makedirs(vis_save_dir)

    for i in range(data_loader.test_data_size):
        if i > 0 and i % 5000 == 0:
            print(f"  ...processed {i} / {data_loader.test_data_size} distances")
        
        # 真实经纬度
        truth_gps = np.array(data_loader.test_list[i].split(',')[1:3]).astype(float)
        
        # 检索出的预测卫星图中心经纬度以及模型预测的 delta 偏移
        prediction_name = data_loader.test_sat_list[order_list[i]]
        prediction_gps_center = np.array(prediction_name.replace('.png', '').split('_')[1:3]).astype(float)
        
        prediction_gps_delta = - Lat_Lng(prediction_gps_center[0], prediction_gps_center[1]) * delta_list[i] / 320.
        prediction_gps = prediction_gps_center + prediction_gps_delta

        # 计算真实位置到预测位置的实际物理距离 (米)
        distance = gps2distance(truth_gps[0], truth_gps[1], prediction_gps[0], prediction_gps[1])
        distance_list.append(distance)

        # 进行图库可视化生成处理
        if i in vis_indices:
            sat_img_path = prediction_name 
            grd_img_path = data_loader.test_list[i]

            # 将真实 GPS 转换为在卫星图(640x640)上的像素偏移量坐标 (相对于中心 320,320)
            unit = Lat_Lng(prediction_gps_center[0], prediction_gps_center[1])
            if unit[0] != 0 and unit[1] != 0:
                truth_delta_lat = (prediction_gps_center[0] - truth_gps[0]) * 320. / unit[0]
                truth_delta_lng = (prediction_gps_center[1] - truth_gps[1]) * 320. / unit[1]
            else:
                truth_delta_lat, truth_delta_lng = 0.0, 0.0

            # X 轴对应 longitude（经度），Y 轴对应 latitude（纬度，向下增大）
            pred_x = int(320. - delta_list[i][1])
            pred_y = int(320. + delta_list[i][0])
            truth_x = int(320. - truth_delta_lng)
            truth_y = int(320. + truth_delta_lat)

            # 加入越界保护，防止圆点画到图外导致崩溃
            pred_x = max(0, min(639, pred_x))
            pred_y = max(0, min(639, pred_y))
            truth_x = max(0, min(639, truth_x))
            truth_y = max(0, min(639, truth_y))

            # 读取该区域的卫星全景图并做标记
            sat_img = cv2.imdecode(np.fromfile(sat_img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if sat_img is None:
                print(f"Warning: Could not read sat image {sat_img_path}")
                continue
            sat_img = cv2.resize(sat_img, (640, 640))

            # 在中心画一个十字作参考
            cv2.line(sat_img, (320, 310), (320, 330), (255, 255, 255), 1)
            cv2.line(sat_img, (310, 320), (330, 320), (255, 255, 255), 1)

            # 圈出真实位置 (绿色) 和预测位置 (红色)
            cv2.circle(sat_img, (pred_x, pred_y), 8, (0, 0, 255), -1) 
            cv2.putText(sat_img, "Pred", (pred_x + 10, pred_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.circle(sat_img, (truth_x, truth_y), 8, (0, 255, 0), -1) 
            cv2.putText(sat_img, "Truth", (truth_x + 10, truth_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            # 用蓝色线连接真实位置与预测位置，直观展示误差长度
            cv2.line(sat_img, (truth_x, truth_y), (pred_x, pred_y), (255, 0, 0), 2)

            # 读取测试用街景图像
            grd_img = cv2.imdecode(np.fromfile(grd_img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if grd_img is not None:
                # 原始街景通常为 1024x2048, 等宽缩放匹配卫星图 (640x320)
                grd_img = cv2.resize(grd_img, (640, 320))
                # 上下拼接 (上面卫星俯视图 640x640，下面测试源街景 640x320)
                concat_img = np.vstack((sat_img, grd_img))
            else:
                concat_img = sat_img

            # 保存图片，名称中标注当前计算的误差(米)
            save_path = os.path.join(vis_save_dir, f"vis_index{i}_error{distance:.2f}m.jpg")
            # 通过 imencode 绕过 cv2.imwrite 中文路径的问题
            cv2.imencode('.jpg', concat_img)[1].tofile(save_path)

    distance_list = np.array(distance_list)
    
    # 距离误差阈值与精度统计
    print("Calculating performance metrics...")
    threshold_list, accuracy_list = distance_accuracy(distance_list)
    
    # 写入性能与精度到 txt
    metrics_file = "metrics_ours.txt"
    with open(metrics_file, 'w', encoding='utf-8') as f:
        f.write("============================================================\n")
        f.write("      Evaluation Metrics for 'Ours (Overall)' Model\n")
        f.write("============================================================\n\n")
        
        f.write("Key Targets Selection (Accuracy @ predefined distance):\n")
        f.write("------------------------------------------------------------\n")
        target_thresholds = [1.0, 5.0, 10.0, 20.0, 30.0, 50.0]
        for tgt in target_thresholds:
            idx = np.argmin(np.abs(threshold_list - tgt))
            t = threshold_list[idx]
            acc = accuracy_list[idx]
            f.write(f">> Accuracy @ ~{t:5.2f}m:  {acc*100:6.2f} %\n")
            
        f.write("\nDetailed Step Outputs:\n")
        f.write("------------------------------------------------------------\n")
        # 隔段输出其它指标以便观察详细的变化趋势
        for t_idx in range(0, len(threshold_list), 10): 
            t = threshold_list[t_idx]
            acc = accuracy_list[t_idx]
            f.write(f"Accuracy @ {t:6.2f}m: {acc*100:5.2f}%\n")
            
    print(f"\nAll DONE!")
    print(f"-> Accuracy metrics have been saved to '{metrics_file}'")
    print(f"-> Visualizations have been saved to directory '{vis_save_dir}/'")

if __name__ == '__main__':
    # 调用并指定可视化图像的抽取数量（在测试集中等距均匀随机生成100张参考图）
    visualize_and_evaluate(num_visualize=100)