import os
import json
from pathlib import Path

TEST_JSON_PATH = Path("/root/test_scenario.json")
LLMPERF_RESULT_PATH = Path("/root/result/")
RNGD_POWER_PATH = Path("/root/result/rngd_power")
SUMMARY_JSON_PATH = Path("/root/test_result.json")
CSV_PATH = Path("/root/test_result.csv")

def get_rngd_avg_power(json_path: str):
    with open(json_path, mode='r') as json_file:
        power_data = json.load(json_file)

    device_power = {}
    power_info = power_data['power']

    for device in power_info[0].keys():
        device_power[device] = [0, 0]

    for power in power_info:
        for device in power.keys():
            if float(power[device]) > 40:

                device_power[device][0] += float(power[device])
                device_power[device][1] += 1
                    
    avg_power = {}

    for device in device_power:
        if device_power[device][1] != 0:
            avg_power[device] = device_power[device][0] / device_power[device][1]
        else:
            avg_power[device] = "-"

    return avg_power

def get_llmperf_result(json_path: str, output_tokens: int):
    with open(json_path, mode='r') as json_file:
        llmperf_data = json.load(json_file)

    llmperf_info = {
        "TTFT(s)": float(llmperf_data['results_ttft_s_mean']),
        "TPOT(ms)": float(llmperf_data['results_inter_token_latency_s_mean']) * 1000,
        "Throughput": (int(llmperf_data['results_num_completed_requests']) / float(llmperf_data['results_end_to_end_latency_s'])) * output_tokens, 
        "e2e_latency_s": float(llmperf_data['results_end_to_end_latency_s']),
        "#Requests": int(llmperf_data['results_num_completed_requests'])
    }
    
    return llmperf_info

def get_test_results(test_scenarios):

    summary = []

    for test_scenario in test_scenarios:
        summary_data = {"model": test_scenario['artifact'], "TP": test_scenario['num_device'], "scenario": []}
        llmperf_result_dir = LLMPERF_RESULT_PATH / f"results-{test_scenario['artifact']}_TP_{test_scenario['num_device']}"
        rngd_power_dir = RNGD_POWER_PATH / f"{test_scenario['artifact']}_TP_{test_scenario['num_device']}"
        for scenario in test_scenario['scenario']:
            scenario_data = {"batch": scenario[2],"input_tokens": scenario[0], "output_tokens": scenario[1]}

            scenario_result_dir = llmperf_result_dir / f"{scenario[0]}.{scenario[1]}.{scenario[2]}"
            llmperf_json_path = scenario_result_dir / f"meta-llama-Meta-Llama-3-1-8B-Instruct_translation_{scenario[0]}_{scenario[1]}_summary.json"
            rngd_power_json_path = rngd_power_dir / f"{scenario[0]}_{scenario[1]}_{scenario[2]}.json"
            if os.path.exists(llmperf_json_path):
                llmperf_result = get_llmperf_result(llmperf_json_path, scenario[1])
                power_result = get_rngd_avg_power(rngd_power_json_path)
                scenario_data.update(llmperf_result)
                scenario_data.update({"device_power": power_result})

                summary_data['scenario'].append(scenario_data)
        summary.append(summary_data)

    with open(SUMMARY_JSON_PATH, mode='w') as json_file:
        json.dump(summary, json_file, ensure_ascii=False, indent="\t")
    return

def load_to_json():
    with open(SUMMARY_JSON_PATH, mode='r') as json_file:
        data = json.load(json_file)
    
    return data


def save_csv(data):
    with open(CSV_PATH, mode='w') as f:
        for info in data:
            model = info['model']
            TP = str(info['TP'])
            scenario = info['scenario']
            f.write(model+"_TP_"+TP+"\n")
            f.write("Batch Size, Input Tokens, Output Tokens, # Requests, TTFT(s), TPOT(ms), Throughput(Tokens/s), e2e Latency(s), Avg Power, 전성비\n")
            for s in scenario[::-1]:
                power = 0.0
                for p in s['device_power']:
                    if s['device_power'][p] != '-':
                        power += float(s['device_power'][p])
                f.write(f"{s['batch']},{s['input_tokens']},{s['output_tokens']},{s['#Requests']},{float(s['TTFT(s)']):.2f},{float(s['TPOT(ms)']):.2f},{float(s['Throughput']):.2f},{float(s['e2e_latency_s']):.2f},{power},{float(s['Throughput'])/power :.2f}\n")
            f.write("\n")


if __name__ == "__main__":
    with open(TEST_JSON_PATH, encoding='UTF-8') as json_file:
        test_configs = json.load(json_file)

    test_scenarios = test_configs['test_scenario']
    get_test_results(test_scenarios)
    save_csv(load_to_json())