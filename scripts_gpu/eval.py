import os
import json
import subprocess
import psutil
import socket
import time
import multiprocessing as mp
from typing import Tuple, List, Dict, Any
from pathlib import Path


JSON_PATH = Path("./test_scenario.json")
DEVICE_STATUS_PATH = Path("../result/gpu_power")

LLMPERF_CMD = "bash ./run_llmperf.sh"


def check_api_server(host, port):
    try:
        with socket.create_connection((host, port), timeout=5):
            return True
    except (socket.timeout, ConnectionRefusedError, OSError):
        return False
    
def kill_all_process(pid):
    """
    Terminates a process and all its child processes given a process ID.

    This function attempts to gracefully terminate the specified process and
    all of its descendant processes in the process tree. It first sends a 
    termination signal to all child processes, and then to the parent process.
    If any processes remain alive after a timeout, they are forcefully killed.

    Args:
        pid (int): The process ID of the parent process to be terminated along 
                   with all of its child processes.

    Returns:
        None

    Exceptions:
        psutil.NoSuchProcess: If the provided PID does not exist, no action is taken.
    """
    try:
        parent_proc = psutil.Process(pid)
        for child_proc in parent_proc.children(recursive=True):
            child_proc.terminate()
        
        parent_proc.terminate()
        
        _, still_alive = psutil.wait_procs(parent_proc.children(recursive=True), timeout=5)
        for p in still_alive:
            p.kill()
        
        parent_proc.wait(timeout=5)
    
    except psutil.NoSuchProcess:
        pass

def open_vllm_api_server(model_name: str, api_key: str, num_device: int, flag: mp.Value):

    cmd = f"vllm serve {model_name} --dtype auto --tensor-parallel-size {num_device} --port 8000"

    api_server = subprocess.Popen([cmd], shell=True) #stdout=subprocess.DEVNULL)

    while flag.value != 2:
        time.sleep(1)
        continue

    kill_all_process(api_server.pid)
    time.sleep(5)

    flag.value = 1
    return 

def api_server_proc(test_configs: List[Dict[str, Any]], flag: mp.Value):
    
    for test_config in test_configs:
        model_name = test_config['model']
        model_id = test_config['model_id']
        api_key = test_config['api_key']
        num_device = test_config['num_device']
        open_vllm_api_server(model_id, api_key, num_device, flag)
        print(f"VLLM Serving API End...{model_name} / #device -> {num_device}")

    flag.value = 3
    return        

def get_gpu_devices_power(test_config: Dict[str, Any], scenario, flag: mp.Value):
    model = test_config['model']
    if not os.path.exists(DEVICE_STATUS_PATH / model):
        os.makedirs(DEVICE_STATUS_PATH / model)

    json_path = (DEVICE_STATUS_PATH / model / f"{scenario[0]}_{scenario[1]}_{scenario[2]}_individuals.json")
    summary_json_path = (DEVICE_STATUS_PATH / model / f"{scenario[0]}_{scenario[1]}_{scenario[2]}_summary.json")
    info = {"model": model, "scenario": scenario, "power": []}
    flag.value = 1

    device_info = {}
    device_cmd = 'sensors | grep nvme'
    process = subprocess.Popen(device_cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    stdout1, stderr = process.communicate()
    output = stdout1.strip()
    device = output.split('\n')

    for idx, d in enumerate(device):
        device_name = d.split('-')[0]
        device_info[idx] = device_name

    with open(json_path, mode='w') as json_file:
        power_cmd = 'nvidia-smi --query-gpu=power.draw --format=csv,noheader'
        while True:
            try:
                process = subprocess.Popen(
                    power_cmd, 
                    shell=True, 
                    stdout=subprocess.PIPE, 
                    stderr=subprocess.PIPE,
                    text=True
                )
                stdout, stderr = process.communicate()
                output = stdout.strip()
                powers = output.split('\n')
                
                device_power = {}
                for idx, power in enumerate(powers):
                    power_info = power.split(' ')
                    power_info = [v for v in power_info if v != '']
                    device_power[f"{device_info[idx]}{idx}"] = power_info[-2]

                info["power"].append(device_power)
                time.sleep(1)
                if flag.value == 0:
                    break
            except Exception as e:
                print(e)
                break
       
        json.dump(info, json_file, ensure_ascii=False, indent="\t")
    
    with open(summary_json_path, mode='w') as summary_json_path:
        summary_info_dict = summary_info(info)
        json.dump(summary_info_dict, summary_json_path, ensure_ascii=False, indent="\t")

    return

def summary_info(info: Dict[str, float]) -> Dict[str, float]:
    summary = {}
    for device_power in info["power"]:
        for device, power in device_power.items():
            if device not in summary:
                summary[device] = []
            summary[device].append(float(power))
    
    for device, power in summary.items():
        summary[device] = sum(power) / len(power)
    
    return summary


def run_llmperf(test_configs: List[Dict[str, Any]], flag: mp.Value):
    num_artifact = len(test_configs)
    idx = 0
    while flag.value < 3:
        while not check_api_server("0.0.0.0", 8000):
            time.sleep(1)
            if flag.value == 3 or idx == num_artifact:
                return
            continue
        print(test_configs)
        model_id = test_configs[idx]['model_id']
        scenarios = test_configs[idx]['scenario']
        for scenario in scenarios:
            cmd = LLMPERF_CMD+f" {model_id} {test_configs[idx]['model']}_TP_{test_configs[idx]['num_device']} {scenario[0]} {scenario[1]} {scenario[2]}"
            llmperf_proc = subprocess.Popen([cmd], cwd='/pvc/data-hjkim/llmperf/scripts_gpu', shell=True)
            device_proc = mp.Process(target=get_gpu_devices_power, args=(test_configs[idx], scenario, flag,))

            device_proc.start()
            llmperf_proc.wait()
            flag.value = 0
            device_proc.join()
            time.sleep(1)

        flag.value = 2
        idx += 1
        if idx > len(test_configs)-1:
            break
        while flag.value != 1:
            continue
    return

if __name__ == "__main__":
    with open(JSON_PATH, encoding='UTF-8') as json_file:
        test_configs = json.load(json_file)
    
    flag = mp.Value('i', 1)

    api_proc = mp.Process(target = api_server_proc, args=(test_configs['test_scenario'], flag,))
    llmperf_proc = mp.Process(target = run_llmperf, args = (test_configs['test_scenario'], flag,))

    api_proc.start()
    llmperf_proc.start()

    try:
        api_proc.join()
        llmperf_proc.join()
    except KeyboardInterrupt:
        kill_all_process(api_proc.pid)
        kill_all_process(llmperf_proc.pid)
    
    time.sleep(5)
    print("End Test!")
    