import sys
import atexit
from pathlib import Path

# Allow this script to load the NaVILA action classifier from the repository
# root while preserving the original OpenFly model path as the default.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from unrealcv import Client  
import cv2  
import numpy as np  
import io
import time
import math
import traceback
import subprocess, threading
import airsim
from common import *
import psutil
import requests
import random
import numpy as np
import torch
from PIL import Image
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor
import os, json
from extern.hf.configuration_prismatic import OpenFlyConfig
from extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
from llava.igks import IGKSConfig, IGKSSelector
from llava.navigation import (
    DillmStyleMFDClassifier,
    LearnedCompletionController,
    SubgoalCompletionClassifier,
    build_subgoal_instruction,
    load_decomposition,
)
from llava.navigation.subgoal_scorer import SigLIPSubgoalScorer


AutoConfig.register("openvla", OpenFlyConfig)
AutoImageProcessor.register(OpenFlyConfig, PrismaticImageProcessor)
AutoProcessor.register(OpenFlyConfig, PrismaticProcessor)
AutoModelForVision2Seq.register(OpenFlyConfig, OpenVLAForActionPrediction)


def kill_env_process(keyword):
    result = subprocess.run(['pgrep', '-n', keyword], stdout=subprocess.PIPE)
    cr_pid = result.stdout.decode().strip()
    if len(cr_pid) > 0:
        subprocess.run(['kill', '-9', cr_pid])

class AirsimBridge:
    def __init__(self, env_name):
        self.env_name = env_name
        self._sim_thread = threading.Thread(target=self._init_airsim_sim)
        self._sim_thread.start()
        time.sleep(10)

        self._client = airsim.MultirotorClient()
        self._client.confirmConnection()
        self._client.enableApiControl(True)
        self._client.armDisarm(True)

        self.distance_to_goal = []
        self.spl = []
        self.success = []
        self.traj_len = 0
        self.pass_len = 0.0
        self.osr = []

    def _init_airsim_sim(self):
        env_dir = "envs/airsim/" + self.env_name

        if not os.path.exists(env_dir):
            raise ValueError(f"Specified directory {env_dir} does not exist")
        
        command = ["bash", f"{env_dir}/LinuxNoEditor/start.sh"]
        self.process = subprocess.Popen(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        stdout, stderr = self.process.communicate()
        # print("Command output:\n", stdout)

    def print_info(self):
        print(f"SR: {self.success[-1]}, OSR: {self.osr[-1]}, NE: {self.distance_to_goal[-1]}, SPL: {self.spl[-1]}")
        return f"SR: {self.success[-1]}, OSR: {self.osr[-1]}, NE: {self.distance_to_goal[-1]}, SPL: {self.spl[-1]}"
    def set_camera_pose(self, x, y, z, pitch, yaw, roll):
        target_pose = airsim.Pose(airsim.Vector3r(x, -y, -z),
                                  airsim.to_quaternion(math.radians(pitch), 0, math.radians(-yaw)))
        self._client.moveByVelocityBodyFrameAsync(0, 0, 0, 0.02)
        self._client.simSetVehiclePose(target_pose, True)

    def set_drone_pos(self, x, y, z, pitch, yaw, roll):
        self._client.moveByVelocityBodyFrameAsync(0, 0, 0, 0.02)
        qua = euler_to_quaternion(pitch, -yaw, roll)
        target_pose = airsim.Pose(airsim.Vector3r(x, y, z),
                                  airsim.Quaternionr(qua[0], qua[1], qua[2], qua[3]))
        self._client.simSetVehiclePose(target_pose, True)
        self._client.moveByVelocityBodyFrameAsync(0, 0, 0, 0.02)
        time.sleep(0.1)

    def _camera_init(self):
        '''Camera initialization'''
        camera_pose = airsim.Pose(airsim.Vector3r(0, 0, 0), airsim.to_quaternion(math.radians(15), 0, 0))
        self._client.simSetCameraPose("0", camera_pose)
        time.sleep(1)

    def _drone_init(self):
        '''Drone initialization'''
        self.set_drone_pos(0, 0, 0, 0, 0, 0)
        time.sleep(1)

    def get_camera_data(self, camera_type = 'color'):
        valid_types = {'color', 'object_mask', 'depth'}
        if camera_type not in valid_types:
            raise ValueError(f"Invalid camera type. Expected one of {valid_types}, but got '{camera_type}'.")

        if camera_type == 'color':
            image_type = airsim.ImageType.Scene
        elif camera_type == 'depth':
            image_type = airsim.ImageType.DepthPlanar
        else:
            image_type = airsim.ImageType.Segmentation

        responses = self._client.simGetImages([airsim.ImageRequest('front_custom', image_type, False, False)])
        response = responses[0]
        if response.pixels_as_float:
            img_data = np.array(response.image_data_float, dtype=np.float32)
            img_data = np.reshape(img_data, (response.height, response.width))
        else:
            img_data = np.frombuffer(response.image_data_uint8, dtype=np.uint8)
            img_data = img_data.reshape(response.height, response.width, 3)

        return img_data

    def save_image(self, image_data, file_path):
        cv2.imwrite(file_path, image_data)

    def process_camera_data(self, file_path, camera_type='color'):
        img = self.get_camera_data(camera_type)
        self.save_image(img, file_path)
        print("Image saved")

class UEBridge:
    def __init__(self, ue_ip, ue_port, env_name):
        self.kill_failed_process()
        time.sleep(10)

        # port = self.find_available_port()

        port = random.randint(9000, 9100)
        print(f"Available port: {port}")
        self.modify_port_in_ini(port, env_name)
        ue_port = port

        self.env_name = env_name
        self._sim_thread = threading.Thread(target=self._init_ue_sim)
        self._sim_thread.start()
        time.sleep(15)

        self._client = Client((ue_ip, ue_port))
        self._connection_check()

        self._camera_init()

        # self._drone_init()  
        self.distance_to_goal = []
        self.spl = []
        self.success = []
        self.traj_len = 0
        self.pass_len = 0.0
        self.osr = []

    def print_info(self):
        print(f"SR: {self.success[-1]}, OSR: {self.osr[-1]}, NE: {self.distance_to_goal[-1]}, SPL: {self.spl[-1]}")
        return f"SR: {self.success[-1]}, OSR: {self.osr[-1]}, NE: {self.distance_to_goal[-1]}, SPL: {self.spl[-1]}"

    def find_available_port(self):
        port = 9000
        while True:
            result = subprocess.run(['lsof', f'-i:{port}'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            netstat_output = result.stdout.decode()

            if f'PID' not in netstat_output:
                return port
            port += 1

    def modify_port_in_ini(self, port, ue_env_name):
        ini_file = f"envs/ue/{ue_env_name}/City_UE52/Binaries/Linux/unrealcv.ini"
        with open(ini_file, 'r') as file:
            lines = file.readlines()

        with open(ini_file, 'w') as file:
            for line in lines:
                if line.startswith("Port="):
                    file.write(f"Port={port}\n")
                else:
                    file.write(line)

    def kill_failed_process(self):
        result = subprocess.run(['pgrep', '-n', 'CrashReport'], stdout=subprocess.PIPE)
        cr_pid = result.stdout.decode().strip()
        if len(cr_pid) > 0:
            subprocess.run(['kill', '-9', cr_pid])

        result = subprocess.run(['pgrep', '-n', 'CitySample'], stdout=subprocess.PIPE)
        cr_pid = result.stdout.decode().strip()
        if len(cr_pid) > 0:
            subprocess.run(['kill', '-9', cr_pid])

    def _init_ue_sim(self):
        env_dir = "envs/ue/" + self.env_name
        if not os.path.exists(env_dir):
            raise ValueError(f"Specified directory {env_dir} does not exist")

        command = ["bash", f"{env_dir}/CitySample.sh"]

        self.process = subprocess.Popen(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        stdout, stderr = self.process.communicate()
        # print("Command output:\n", stdout)
        time.sleep(2)

    def __del__(self):
        self._client.disconnect()

    def _connection_check(self):
        '''Check if connected'''
        if self._client.connect():
            print('UnrealCV connected successfully')
        else:
            raise ConnectionError('UnrealCV is not connected')

    def set_camera_pose(self, x, y, z, pitch, yaw, roll):
        '''Set camera position'''
        x = x * 100
        y = - y * 100
        z = z * 100
        camera_settings = {
            'location': {'x': x, 'y': y, 'z': z},
            'rotation': {'pitch': pitch, 'yaw': -yaw, 'roll': roll}
        }

        self._client.request('vset /camera/0/location {x} {y} {z}'.format(**camera_settings['location']))
        self._client.request('vset /camera/1/location {x} {y} {z}'.format(**camera_settings['location']))
        self._client.request('vset /camera/0/rotation {pitch} {yaw} {roll}'.format(**camera_settings['rotation']))
        self._client.request('vset /camera/1/rotation {pitch} {yaw} {roll}'.format(**camera_settings['rotation']))
        print('camera_settings', camera_settings)

    def _camera_init(self):
        '''Camera initialization'''
        time.sleep(2)
        self._client.request('vset /cameras/spawn')
        self._client.request('vset /camera/1/size 1920 1080')
        time.sleep(2)
        self.set_camera_pose(150, 400, 15, 0, 0, 0)  # Initial position
        time.sleep(2)

    def get_camera_data(self, camera_type = 'lit'):
        valid_types = {'lit', 'object_mask', 'depth'}
        if camera_type not in valid_types:
            raise ValueError(f"Invalid camera type. Expected one of {valid_types}, but got '{camera_type}'.")

        if camera_type == 'lit':
            data = self._client.request('vget /camera/1/lit png')
            return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        elif camera_type == 'object_mask':
            data = self._client.request('vget /camera/1/object_mask png')
            return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        elif camera_type == 'depth':
            data = self._client.request('vget /camera/1/depth npy')
            depth_np = np.load(io.BytesIO(data))
            return depth_np  # Return depth data

    def save_image(self, image_data, file_path):
        cv2.imwrite(file_path, image_data)

    def process_camera_data(self, file_path, camera_type='lit'):
        img = self.get_camera_data(camera_type)
        self.save_image(img, file_path)

class GSBridge:  
    def __init__(self, env_name):  
        self.env_name = env_name
        self._sim_thread = threading.Thread(target=self._init_gs_sim)
        self._sim_thread.start()
        self.url = "http://localhost:18080/render"
        time.sleep(10)

        self.distance_to_goal = []
        self.spl = []
        self.success = []
        self.traj_len = 0
        self.pass_len = 0.0
        self.osr = []

    def print_info(self):
        print(f"SR: {self.success[-1]}, OSR: {self.osr[-1]}, NE: {self.distance_to_goal[-1]}, SPL: {self.spl[-1]}")
        return f"SR: {self.success[-1]}, OSR: {self.osr[-1]}, NE: {self.distance_to_goal[-1]}, SPL: {self.spl[-1]}"

    def _init_gs_sim(self):
        # dataset_dir = "envs/gs/" + self.env_name  
        dataset_dir = "/media/pjlabrl/hdd/all_files_relate_to_3dgs/reconstruction_result/nwpu02"
        gs_vis_tool_dir = "envs/gs/SIBR_viewers/"  
        if not os.path.exists(dataset_dir):
            raise ValueError(f"Specified directory {dataset_dir} does not exist")
        command = [
            gs_vis_tool_dir + "install/bin/SIBR_gaussianHierarchyViewer_app",
            "--path", f"{dataset_dir}/camera_calibration/aligned",
            "--scaffold", f"{dataset_dir}/output/scaffold/point_cloud/iteration_30000",
            "--model-path", f"{dataset_dir}/output/merged.hier",
            "--images-path", f"{dataset_dir}/camera_calibration/rectified/images"
        ]
        self.process = subprocess.Popen(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        stdout, stderr = self.process.communicate()
        print("Command output:\n", stdout)

    def transform_euler_to_new_frame(self, roll, pitch, yaw):
        R = euler_to_rotation_matrix(roll, pitch, yaw)
        transformation_matrix = np.array([
            [0, -1, 0],
            [1, 0, 0],
            [0, 0, -1]
        ])
        new_R = np.dot(transformation_matrix, R)
        new_roll, new_pitch, new_yaw = rotation_matrix_to_euler_angles(new_R)
        return new_roll, new_pitch, new_yaw
    
    def rotation_matrix_roll(self, roll):
        return np.array([
            [1, 0, 0],
            [0, np.cos(roll), -np.sin(roll)],
            [0, np.sin(roll), np.cos(roll)]
        ])

    def rotation_matrix_pitch(self, pitch):
        return np.array([
            [np.cos(pitch), 0, np.sin(pitch)],
            [0, 1, 0],
            [-np.sin(pitch), 0, np.cos(pitch)]
        ])

    def rotation_matrix_yaw(self, yaw):
        return np.array([
            [np.cos(yaw), -np.sin(yaw), 0],
            [np.sin(yaw), np.cos(yaw), 0],
            [0, 0, 1]
        ])

    def transform_to_camera_frame(self, roll, pitch, yaw):
        R_roll = self.rotation_matrix_roll(roll)
        R_pitch = self.rotation_matrix_pitch(pitch)
        R_yaw = self.rotation_matrix_yaw(yaw)
        R_combined = np.dot(R_pitch, np.dot(R_yaw, R_roll))
        QW, QX, QY, QZ = rotation_matrix_to_quaternion(R_combined)
        print(f"QW: {QW}, QX: {QX}, QY: {QY}, QZ: {QZ}")
        transformation_matrix = np.array([
            [0, -1, 0],
            [0, 0, -1],
            [1, 0, 0]
        ])
        new_R = np.dot(transformation_matrix, R_combined)
        QW_new, QX_new, QY_new, QZ_new = rotation_matrix_to_quaternion(new_R)
        return QW_new, QX_new, QY_new, QZ_new

    def set_camera_pose(self, x, y, z, pitch, yaw, roll, path_params):
        yaw = -yaw
        pitch = -40
        QW, QX, QY, QZ = self.transform_to_camera_frame(math.radians(roll), math.radians(pitch), math.radians(yaw))
        camera_position = world2cam_WXYZ(x, y, z, QW, QX, QY, QZ)
        quat = [QW, QX, QY, QZ]
        camera_id = 0
        image_name = "00000000.png"
        image_data = f"{camera_id} {' '.join(map(str, quat))} {' '.join(map(str, [camera_position[0], camera_position[1], camera_position[2]]))} {0} {image_name}"
        camera_params = f"0 PINHOLE 1436 1077 718.861 718.861 718 538.5"
        data = {
            "camera": camera_params,
            "image": image_data,
            "path": path_params
        }
        print(data)
        try:
            response = requests.post(self.url, data=data)
            if response.status_code == 200:
                print("Request successful!")
                print(response.text) 
            else:
                print(f"Request failed, status code: {response.status_code}")
                print(response.text)
            memory = psutil.virtual_memory()
            print(memory.percent)
            if memory.percent >= 90:
                print("Memory usage is above 90%")
                self.process.terminate()
                self.__init__()
        except requests.RequestException as e:
            print(f"Error during request: {e}")
            time.sleep(20)

    def process_camera_data(self, file_path):
        pass



def get_images(lst,if_his,step):
    if if_his is False:
        return lst[-1]
    else:
        if step == 1:
            if len(lst) >= 2:
                return [lst[-2], lst[-1]]
            elif len(lst) == 1:
                return [lst[0], lst[0]]
        elif step == 2:
            if len(lst) >= 3:
                return lst[-3:]
            elif len(lst) == 2:
                return [lst[0], lst[0], lst[1]]
            elif len(lst) == 1:
                return [lst[0],lst[0], lst[0]]

def convert_to_action_id(action):
    action_dict = {
        "0": np.array([1, 0, 0, 0, 0, 0, 0, 0]).astype(np.float32),  # stop
        "1": np.array([0, 3, 0, 0, 0, 0, 0, 0]).astype(np.float32),  # move forward
        "2": np.array([0, 0, 15, 0, 0, 0, 0, 0]).astype(np.float32),  # turn left 30
        "3": np.array([0, 0, 0, 15, 0, 0, 0, 0]).astype(np.float32),  # turn right 30
        "4": np.array([0, 0, 0, 0, 2, 0, 0, 0]).astype(np.float32),  # go up
        "5": np.array([0, 0, 0, 0, 0, 2, 0, 0]).astype(np.float32),  # go down
        "6": np.array([0, 0, 0, 0, 0, 0, 5, 0]).astype(np.float32),  # move left
        "7": np.array([0, 0, 0, 0, 0, 0, 0, 5]).astype(np.float32),  # move right
        "8": np.array([0, 6, 0, 0, 0, 0, 0, 0]).astype(np.float32),  # move forward 6
        "9": np.array([0, 9, 0, 0, 0, 0, 0, 0]).astype(np.float32),  # move forward 9
    }
    action_values = list(action_dict.values())
    result = 0

    matched = False
    for idx, value in enumerate(action_values):
        if np.array_equal(action, value):
            result = idx
            matched = True
            break
    # If no match is found, default to 0
    if not matched:
        result = 0
    return result

def get_action(
    policy,
    processor,
    image_list,
    text,
    his,
    if_his=False,
    his_step=0,
    selected_history=None,
    history_valid_mask=None,
):

    # Otherwise, generate new actions using the policy
    if selected_history is None:
        image_list = get_images(image_list, if_his, his_step)
    else:
        image_list = [image_list[-1]]

    if isinstance(image_list, np.ndarray):
        img = image_list
        img = Image.fromarray(img)
        images = [img, img, img]
    else:
        images = []
        for img in image_list:
            img = Image.fromarray(img)
            images.append(img)
        
    prompt = text
    if processor is None:
        # NaVILA owns its tokenizer and image processor.  Its classifier always
        # returns one of the ten exact OpenFly vectors.
        if selected_history is None:
            target_frames = int(getattr(policy.config, "num_video_frames", len(images)))
            if images and len(images) < target_frames:
                images = [images[0]] * (target_frames - len(images)) + images
            images = images[-target_frames:]
            action = policy.predict_action(image=images, instruction=prompt)
        else:
            action = policy.predict_action(
                image=images[-1],
                history_images=selected_history,
                history_valid_mask=history_valid_mask,
                instruction=prompt,
            )
    else:
        inputs = processor(prompt, images).to("cuda:0", dtype=torch.bfloat16)
        action = policy.predict_action(**inputs, unnorm_key="vlnv1", do_sample=False)
    print("raw action:", action)
    action = action.round().astype(int)

    # Convert action_chunk to action IDs
    action_id = convert_to_action_id(action)

    cur_action = action_id
    print("Action:", action_id)
    return cur_action

def calculate_distance(point1, point2):
    return math.sqrt((point2[0] - point1[0])**2 + 
                     (point2[1] - point1[1])**2 + 
                     (point2[2] - point1[2])**2)


def calculate_path_length(positions):
    """Sum consecutive 3D segments in a reference or predicted trajectory."""
    return sum(calculate_distance(start, end) for start, end in zip(positions, positions[1:]))


def calculate_spl(success, shortest_path_length, traveled_path_length):
    """Compute Success weighted by Path Length (SPL) for one episode."""
    if not success:
        return 0.0
    denominator = max(float(shortest_path_length), float(traveled_path_length))
    if denominator <= 1e-8:
        return 1.0
    return min(1.0, float(shortest_path_length) / denominator)


def load_episode_decomposition(decomposition_root, episode_id, instruction):
    if not decomposition_root:
        return None
    root = Path(decomposition_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Decomposition directory does not exist: {root}")
    path = root / f"{episode_id}.json"
    if not path.is_file():
        print(f"Warning: no decomposition for {episode_id}; using the original instruction")
        return None
    return load_decomposition(path, expected_instruction=instruction)

def getPoseAfterMakeAction(new_pose, action):
    x, y, z, yaw = new_pose

    # Define step size
    step_size = 3.0  # Translation step size (units can be adjusted as needed)

    # Update new_pose based on action value
    if action == 0:
        pass
    elif action == 1:
        x += step_size * math.cos(yaw)
        y += step_size * math.sin(yaw)
    elif action == 2:
        yaw += math.radians(30)
    elif action == 3:
        yaw -= math.radians(30)
    elif action == 4:
        z += step_size
    elif action == 5:
        z -= step_size
    elif action == 6:
        x -= step_size * math.sin(yaw)
        y += step_size * math.cos(yaw)
    elif action == 7:
        x += step_size * math.sin(yaw)
        y -= step_size * math.cos(yaw)
    elif action == 8:
        x += step_size * math.cos(yaw) *2
        y += step_size * math.sin(yaw) *2
    elif action == 9:
        x += step_size * math.cos(yaw) *3
        y += step_size * math.sin(yaw) *3

    yaw = (yaw + math.pi) % (2 * math.pi) - math.pi

    return [x, y, z, yaw]

def main():
    eval_info = os.environ.get("OPENFLY_EVAL_INFO", "configs/eval.json")
    stop_on_final_subgoal_entry = os.environ.get("SUBGOAL_STOP_ON_FINAL_ENTRY", "0") == "1"
    if stop_on_final_subgoal_entry and not os.environ.get("SUBGOAL_COMPLETION_CHECKPOINT"):
        raise ValueError("SUBGOAL_STOP_ON_FINAL_ENTRY requires SUBGOAL_COMPLETION_CHECKPOINT")

    eval_run_id = os.environ.get("OPENFLY_EVAL_RUN_ID", time.strftime("%Y%m%d-%H%M%S"))
    eval_log_dir = Path(
        os.environ.get("OPENFLY_EVAL_LOG_DIR", REPOSITORY_ROOT / "logs" / "eval")
    )
    results_path = Path(
        os.environ.get(
            "OPENFLY_EVAL_RESULTS_PATH", eval_log_dir / f"eval-{eval_run_id}.samples.jsonl"
        )
    )
    summary_path = Path(
        os.environ.get(
            "OPENFLY_EVAL_SUMMARY_PATH", eval_log_dir / f"eval-{eval_run_id}.summary.json"
        )
    )
    results_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text("", encoding="utf-8")
    evaluation_started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    print(f"Per-sample evaluation results: {results_path}")
    print(f"Evaluation summary: {summary_path}")

    f = open(eval_info, 'r')
    all_eval_info = json.loads(f.read())
    f.close()

    navila_model_path = os.environ.get("NAVILA_MODEL_PATH")
    sample_results = []
    evaluation_state = {"attempted_samples": 0, "finalized": False}

    def finalize_evaluation():
        """Persist and print aggregate metrics, including on abnormal exits."""
        if evaluation_state["finalized"]:
            return
        evaluation_state["finalized"] = True

        evaluated_samples = len(sample_results)
        metric_denominator = evaluated_samples if evaluated_samples > 0 else 1
        success_rate = sum(result["success"] for result in sample_results) / metric_denominator
        oracle_success_rate = (
            sum(result["oracle_success"] for result in sample_results) / metric_denominator
        )
        stop_rate = sum(result["stopped"] for result in sample_results) / metric_denominator
        mean_navigation_error = (
            sum(result["navigation_error"] for result in sample_results) / metric_denominator
        )
        mean_spl = sum(result["spl"] for result in sample_results) / metric_denominator
        expected_samples = len(all_eval_info)
        is_complete = evaluated_samples == expected_samples

        summary = {
            "run_id": eval_run_id,
            "status": "complete" if is_complete else "partial",
            "started_at": evaluation_started_at,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "evaluation_config": str(eval_info),
            "model_path": navila_model_path,
            "completion_method": os.environ.get("SUBGOAL_COMPLETION_METHOD", "temporal_gru"),
            "stop_on_final_subgoal_entry": stop_on_final_subgoal_entry,
            "final_subgoal_entry_stops": sum(result["stopped_on_final_subgoal_entry"] for result in sample_results),
            "expected_samples": expected_samples,
            "attempted_samples": evaluation_state["attempted_samples"],
            "evaluated_samples": evaluated_samples,
            "successful_samples": sum(result["success"] for result in sample_results),
            "image_error_samples": sum(result["image_error"] for result in sample_results),
            "success_rate": success_rate,
            "oracle_success_rate": oracle_success_rate,
            "stop_rate": stop_rate,
            "mean_navigation_error": mean_navigation_error,
            "mean_spl": mean_spl,
            "per_sample_results": str(results_path),
        }

        print("\nFinal evaluation metrics", flush=True)
        print(
            f"Status: {summary['status']} "
            f"({evaluated_samples}/{expected_samples} samples evaluated)",
            flush=True,
        )
        print(f"SR: {success_rate:.4f}", flush=True)
        print(f"OSR: {oracle_success_rate:.4f}", flush=True)
        print(f"NE: {mean_navigation_error:.4f}", flush=True)
        print(f"SPL: {mean_spl:.4f}", flush=True)
        print(f"Stop Rate: {stop_rate:.4f}", flush=True)

        try:
            summary_path.write_text(
                json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            print(f"Saved per-sample results to {results_path}", flush=True)
            print(f"Saved evaluation summary to {summary_path}", flush=True)
        except Exception:
            print(f"Failed to save evaluation summary to {summary_path}", file=sys.stderr, flush=True)
            traceback.print_exc()

    atexit.register(finalize_evaluation)
    
    # Load model
    if navila_model_path:
        from llava.model.builder import load_pretrained_model

        eval_device = os.environ.get("NAVILA_EVAL_DEVICE", "cuda:0")
        _, policy, _, _ = load_pretrained_model(
            navila_model_path,
            Path(navila_model_path).name,
            device=eval_device,
            device_map={"": eval_device},
        )
        if policy.get_action_head() is None:
            raise ValueError(f"NaVILA checkpoint has no OpenFly action head: {navila_model_path}")
        processor = None
    else:
        model_name_or_path="IPEC-COMMUNITY/openfly-agent-7b"
        processor = AutoProcessor.from_pretrained(model_name_or_path)
        policy = AutoModelForVision2Seq.from_pretrained(
            model_name_or_path,
            attn_implementation="flash_attention_2",  # [Optional] Requires `flash_attn`
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        ).to("cuda:0")

    igks_selector = None
    if processor is None:
        igks_setting = os.environ.get("NAVILA_ENABLE_IGKS")
        enable_igks = (
            igks_setting.lower() not in {"0", "false", "no"}
            if igks_setting is not None
            else bool(getattr(policy.config, "enable_igks", False))
        )
        if enable_igks:
            igks_selector = IGKSSelector(
                IGKSConfig(
                    capacity=int(getattr(policy.config, "history_num_frames", 4)),
                    threshold_scale=float(
                        os.environ.get(
                            "IGKS_THRESHOLD_SCALE",
                            getattr(policy.config, "igks_threshold_scale", 0.5),
                        )
                    ),
                    redundancy_threshold=float(
                        os.environ.get(
                            "IGKS_REDUNDANCY_THRESHOLD",
                            getattr(policy.config, "igks_redundancy_threshold", 0.9),
                        )
                    ),
                    spacy_model=os.environ.get("IGKS_SPACY_MODEL", "en_core_web_sm"),
                    bert_model_path=os.environ.get(
                        "IGKS_BERT_MODEL_PATH", "/mnt/sdc/weiguanzhao/Navila-W-Journal/bert"
                    ),
                    noun_classifier_path=os.environ.get(
                        "IGKS_NOUN_CLASSIFIER_PATH",
                        "/mnt/sdc/weiguanzhao/Navila-W-Journal/bert/bert_scene_object_classifier.pt",
                    ),
                    siglip_model_path=os.environ.get(
                        "IGKS_SIGLIP_MODEL_PATH",
                        "/mnt/sdc/weiguanzhao/Navila-W-Journal/siglip-base-patch16-224",
                    ),
                    detector_model_path=os.environ.get(
                        "IGKS_DETECTOR_MODEL_PATH",
                        "/mnt/sdc/weiguanzhao/Navila-W-Journal/keyframe/yolov8n.pt",
                    ),
                    device=os.environ.get("IGKS_DEVICE", "cpu"),
                )
            )

    completion_controller = None
    subgoal_scorer = None
    completion_checkpoint = os.environ.get("SUBGOAL_COMPLETION_CHECKPOINT")
    completion_method = os.environ.get("SUBGOAL_COMPLETION_METHOD", "temporal_gru").lower()
    decomposition_root = os.environ.get("OPENFLY_DECOMPOSITION_ROOT")
    if completion_checkpoint:
        if processor is not None:
            raise ValueError("Learned subgoal completion currently requires a NaVILA checkpoint")
        if not decomposition_root:
            raise ValueError("Set OPENFLY_DECOMPOSITION_ROOT when using SUBGOAL_COMPLETION_CHECKPOINT")
        completion_device = os.environ.get("SUBGOAL_COMPLETION_DEVICE", "cpu")
        if completion_method == "dillm_mfd":
            completion_model = DillmStyleMFDClassifier.load_checkpoint(
                completion_checkpoint, device=completion_device
            )
        elif completion_method == "temporal_gru":
            completion_model = SubgoalCompletionClassifier.load_checkpoint(
                completion_checkpoint, device=completion_device
            )
        else:
            raise ValueError(
                "SUBGOAL_COMPLETION_METHOD must be 'temporal_gru' or 'dillm_mfd', "
                f"got {completion_method!r}"
            )
        completion_controller = LearnedCompletionController(
            completion_model,
            threshold=float(os.environ.get("SUBGOAL_COMPLETION_THRESHOLD", "0.7")),
            confirmation_frames=int(os.environ.get("SUBGOAL_COMPLETION_CONFIRMATION_FRAMES", "2")),
            min_steps=int(os.environ.get("SUBGOAL_COMPLETION_MIN_STEPS", "3")),
        )
        subgoal_scorer = SigLIPSubgoalScorer(
            os.environ.get(
                "SUBGOAL_SIGLIP_MODEL_PATH",
                "/mnt/sdc/weiguanzhao/Navila-W-Journal/siglip-base-patch16-224",
            ),
            device=os.environ.get("SUBGOAL_SIGLIP_DEVICE", "cpu"),
        )

    # Test metrics
    data_num = 0
    MAX_STEP = 100

    # Group by environment type
    env_groups = {}
    for eval_index, item in enumerate(all_eval_info):
        item.setdefault("_eval_id", f"eval-{eval_index:06d}")
        env_type = item["image_path"].split("/")[0]  # Get environment type
        if env_type not in env_groups:
            env_groups[env_type] = []
        env_groups[env_type].append(item)
    
    # Process each environment type sequentially
    for env_name, eval_info in env_groups.items():
        print(f"Starting evaluation of environment: {env_name}, with {len(eval_info)} data entries")
        time.sleep(5)
        
        # Create appropriate environment bridge based on environment type
        if "airsim" in env_name:
            env_bridge = AirsimBridge(env_name)
            pos_ratio = 1.0
        elif "ue" in env_name:
            env_bridge = UEBridge(ue_ip="127.0.0.1", ue_port="9000", env_name=env_name)
            pos_ratio = 1.0
        elif "gs" in env_name:
            env_bridge = GSBridge(env_name)
            pos_ratio = 5.15
        else:
            print(f"Unknown environment type: {env_name}, skipping")
            continue
        
        # Evaluate all data for current environment
        for idx, item in enumerate(eval_info):
            acts = []  # Reset action list
            data_num += 1
            evaluation_state["attempted_samples"] = data_num
            pos_list = item['pos']
            original_text = item['gpt_instruction']
            text = original_text
            decomposition = None
            subgoal_index = 0
            completed_subgoals = []
            hierarchical_finished = False
            stopped_on_final_subgoal_entry = False
            if completion_controller is not None:
                decomposition = load_episode_decomposition(
                    decomposition_root,
                    str(item.get("episode_id", item["_eval_id"])),
                    original_text,
                )
                completion_controller.reset()
                if decomposition is not None:
                    text = build_subgoal_instruction(decomposition.subgoals[0])
            if igks_selector is not None:
                igks_selector.reset(text)
            start_postion = pos_list[0]
            start_yaw = item['yaw'][0]
            new_pose = [start_postion[0], start_postion[1], start_postion[2], start_yaw]
            end_position = pos_list[-1]
            print(f"Sample {idx}: {start_postion} -> {end_position}, initial heading: {start_yaw}")
            
            stop_error = 1
            image_error = False
            image_error_message = None
            
            # Set camera pose
            pitch = -45.0 if 'high' in item['image_path'] else 0.0
            env_bridge.set_camera_pose(
                start_postion[0]/pos_ratio, 
                start_postion[1]/pos_ratio, 
                start_postion[2]/pos_ratio, 
                pitch, 
                np.rad2deg(start_yaw), 
                0
            )
            
            step = 0
            flag_osr = 0
            image_list = []
            env_bridge.pass_len = 0.0
            old_pose = new_pose
            
            while step < MAX_STEP:
                # Ablation: entering the last subgoal is sufficient to STOP.
                # This also handles single-subgoal episodes at their initial pose.
                if (
                    stop_on_final_subgoal_entry
                    and decomposition is not None
                    and subgoal_index == len(decomposition.subgoals) - 1
                ):
                    stopped_on_final_subgoal_entry = True
                    acts.append(0)
                    stop_error = 0
                    if calculate_distance(end_position, new_pose) < 20 and flag_osr != 2:
                        flag_osr = 2
                        env_bridge.osr.append(1)
                    print("Forced STOP on final subgoal entry (ablation)")
                    break
                try:
                    raw_image = env_bridge.get_camera_data()
                    cv2.imwrite("test/cur_img.jpg", raw_image)
                    image = raw_image
                    current_pil = Image.fromarray(image).convert("RGB")

                    if decomposition is not None:
                        text = build_subgoal_instruction(
                            decomposition.subgoals[subgoal_index], completed_subgoals
                        )
                    
                    image_list.append(image)
                    selected_history = None
                    history_valid_mask = None
                    if igks_selector is not None:
                        selected_history, history_valid_mask = igks_selector.get_memory()
                    model_action = get_action(
                        policy,
                        processor,
                        image_list,
                        text,
                        acts,
                        if_his=True,
                        his_step=2,
                        selected_history=selected_history,
                        history_valid_mask=history_valid_mask,
                    )
                    if igks_selector is not None:
                        igks_selector.update(current_pil, step)

                    completion_decision = None
                    if decomposition is not None:
                        current_subgoal = decomposition.subgoals[subgoal_index]
                        is_final_subgoal = subgoal_index == len(decomposition.subgoals) - 1
                        next_subgoal = None if is_final_subgoal else decomposition.subgoals[subgoal_index + 1]
                        score_current, score_next = subgoal_scorer.score(
                            current_pil, current_subgoal, next_subgoal
                        )
                        completion_decision = completion_controller.observe(
                            score_current=score_current,
                            score_next=score_next,
                            action_id=model_action,
                            is_final=is_final_subgoal,
                            max_steps=current_subgoal.max_steps,
                        )
                        complete_now = completion_decision.confirmed or completion_decision.timed_out
                        print(
                            f"Subgoal={current_subgoal.id} current={score_current:.3f} "
                            f"next={score_next} completion={completion_decision.probability:.3f} "
                            f"confirmed={completion_decision.confirmed} timed_out={completion_decision.timed_out}"
                        )
                        if complete_now:
                            completed_subgoals.append(f"{current_subgoal.action} {current_subgoal.landmark}")
                            if is_final_subgoal:
                                hierarchical_finished = True
                                model_action = 0
                            else:
                                subgoal_index += 1
                                completion_controller.reset()
                                if stop_on_final_subgoal_entry and subgoal_index == len(decomposition.subgoals) - 1:
                                    # Do not execute the proposed action after the
                                    # controller has already switched to the final subgoal.
                                    stopped_on_final_subgoal_entry = True
                                    model_action = 0
                                    print("Forced STOP on final subgoal entry (ablation)")
                                next_instruction = build_subgoal_instruction(
                                    decomposition.subgoals[subgoal_index], completed_subgoals
                                )
                                if igks_selector is not None:
                                    igks_selector.reset(next_instruction)
                                print(f"Switched to subgoal {decomposition.subgoals[subgoal_index].id}")
                    acts.append(model_action)
                    new_pose = getPoseAfterMakeAction(new_pose, model_action)
                    print(f"Environment: {env_name}, Sample: {idx}, Step: {step}, Action: {model_action}, New position: {new_pose}")
                    env_bridge.set_camera_pose(
                        new_pose[0]/pos_ratio, 
                        new_pose[1]/pos_ratio, 
                        new_pose[2]/pos_ratio, 
                        pitch, 
                        np.rad2deg(new_pose[3]), 
                        0
                    )
                    env_bridge.pass_len += calculate_distance(old_pose, new_pose)
                    dis = calculate_distance(end_position, new_pose)
                    if dis < 20 and flag_osr != 2:
                    # if dis < 25 and flag_osr != 2:
                        flag_osr = 2
                        env_bridge.osr.append(1)
                    old_pose = new_pose

                    allow_unconfirmed_stop = os.environ.get(
                        "SUBGOAL_ALLOW_UNCONFIRMED_FINAL_STOP", "0"
                    ) == "1"
                    should_stop = model_action == 0 and (
                        decomposition is None
                        or hierarchical_finished
                        or stopped_on_final_subgoal_entry
                        or (
                            subgoal_index == len(decomposition.subgoals) - 1
                            and allow_unconfirmed_stop
                        )
                    )
                    if should_stop:
                        stop_error = 0
                        break
                    step += 1
                except Exception as e:
                    print(f"Error processing image: {e}")
                    image_error_message = traceback.format_exc()
                    print(image_error_message, end="")
                    image_error = True
                    break

            dis = calculate_distance(end_position, new_pose)
            # Each reference position corresponds to one action waypoint in
            # eval.json. The sum of its segments is the reference path length;
            # the straight-line start-to-goal distance underestimates routes
            # with turns and produces inflated SPL values.
            env_bridge.traj_len = calculate_path_length(pos_list)
            env_bridge.distance_to_goal.append(dis)
            is_success = dis < 20
            # is_success = dis < 25
            if is_success:
                env_bridge.success.append(1)
            else:
                env_bridge.success.append(0)
            sample_spl = calculate_spl(is_success, env_bridge.traj_len, env_bridge.pass_len)
            env_bridge.spl.append(sample_spl)
            if flag_osr == 0:
                env_bridge.osr.append(0)
            env_bridge.print_info()

            sample_result = {
                "eval_id": item["_eval_id"],
                "episode_id": str(item.get("episode_id", item["_eval_id"])),
                "environment": env_name,
                "environment_sample_index": idx,
                "instruction": original_text,
                "success": int(dis < 20),
                # "success": int(dis < 25),
                "oracle_success": int(flag_osr == 2),
                "navigation_error": float(dis),
                "spl": float(sample_spl),
                "shortest_path_distance": float(env_bridge.traj_len),
                "reference_path_length": float(env_bridge.traj_len),
                "executed_path_length": float(env_bridge.pass_len),
                "stopped": stop_error == 0,
                "steps": len(acts),
                "actions": [int(action) for action in acts],
                "image_error": image_error,
                "error": image_error_message,
                "completed_subgoals": completed_subgoals,
                "final_subgoal_index": subgoal_index if decomposition is not None else None,
                "hierarchical_finished": hierarchical_finished,
                "stopped_on_final_subgoal_entry": stopped_on_final_subgoal_entry,
            }
            sample_results.append(sample_result)
            with results_path.open("a", encoding="utf-8") as results_file:
                results_file.write(json.dumps(sample_result, ensure_ascii=False) + "\n")

            if image_error:
                continue
                
        
        # Clean up environment resources
        print(f"Completed evaluation of environment {env_name}")
        kill_env_process("AirVLN")
        kill_env_process("guangzhou")
        kill_env_process("shanghai")
        kill_env_process("CitySample")
        kill_env_process("CrashReport")

        del env_bridge
        import gc
        gc.collect()
    
    finalize_evaluation()
    atexit.unregister(finalize_evaluation)


if __name__ == '__main__':
    main()
