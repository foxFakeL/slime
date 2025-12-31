import ray
from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_WEIGHTS

try:
    from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH
except ImportError:
    GPU_MEMORY_TYPE_CUDA_GRAPH = None

from slime.ray.placement_group import create_placement_groups, create_rollout_manager, create_training_models
from slime.utils.arguments import parse_args
from slime.utils.logging_utils import configure_logger
from slime.utils.misc import should_run_periodic_action
from slime.utils.tracking_utils import init_tracking

import numpy as np
import torch.distributed as dist
import os
def extract_rollout_data(rollout_data_ref):
    dp_size = len(rollout_data_ref)
    rollout_data = []
    for dp_rank in range(dp_size):
        rollout_data_per_rank = ray.get(rollout_data_ref[dp_rank].inner)

        partition = rollout_data_per_rank.pop("partition")
        total_lengths = rollout_data_per_rank["total_lengths"]

        rollout_data_per_rank["total_lengths"] = [total_lengths[i] for i in partition]
        rollout_data.append(rollout_data_per_rank)

    return rollout_data

def extract_routing_info(rollout_data):
    routing_info = []
    dataset_original_index_list = []
    for rank_data in rollout_data:
        routing_info.append(rank_data["rollout_routed_experts"])
        dataset_original_index_list.append(rank_data["dataset_original_index"])
    return routing_info, dataset_original_index_list

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
def save_routing_to_parquet(routing_info, dataset_original_index, rollout_id, base_path='/workspace/routing_info/', time="000"):
    data_list = []
    
    # routing_info 此时是 [rank][batch_list][tokens_variable, 48, 8]
    for rank in range(len(routing_info)):
        # 这里的 batch_data 是一个 list，每个元素是一个 numpy array
        batch_data = routing_info[rank]
        batch_index = dataset_original_index[rank]
        
        for i in range(len(batch_data)):
            # 针对每个变长样本，单独转换类型
            sample_routing = batch_data[i].astype(np.int8) # [tokens_v, 48, 8]
            num_tokens = sample_routing.shape[0]
            
            row = {
                "time": time,
                "rollout_id": rollout_id,
                "dataset_original_index": batch_index[i],
                "num_tokens": num_tokens
            }
            
            # 按层提取
            for l_idx in range(48):
                # 每一层的数据量是 [num_tokens * 8]
                # 即使 num_tokens 不同，Parquet 的 List 类型也能处理
                layer_data = sample_routing[:, l_idx, :].flatten()
                row[f"l{l_idx}"] = layer_data.tolist()
            
            data_list.append(row)
    
    # 转换为 DataFrame
    df = pd.DataFrame(data_list)
    
    # 确保目录存在
    os.makedirs(base_path, exist_ok=True)
    
    # 转换为 Arrow Table
    table = pa.Table.from_pandas(df)
    
    # 写入 Parquet。建议开启压缩，因为 int8 的重复率通常很高
    pq.write_to_dataset(
        table, 
        root_path=base_path, 
        partition_cols=['time'],
        compression='snappy' # 推荐 snappy 或 zstd
    )
    
    
def train(args):
    configure_logger()
    # allocate the GPUs
    pgs = create_placement_groups(args)
    init_tracking(args)
    args.host = '127.0.0.1'
    args.port = '3456'
    # create the rollout manager, with sglang engines inside.
    # need to initialize rollout manager first to calculate num_rollout
    rollout_manager, num_rollout_per_epoch = create_rollout_manager(args, pgs["rollout"])

    # create the actor and critic models
    actor_model, critic_model = create_training_models(args, pgs, rollout_manager)

    if args.offload_rollout:
        ray.get(rollout_manager.onload.remote(tags=[GPU_MEMORY_TYPE_WEIGHTS]))

    # always update weight first so that sglang has the loaded weights from training.
    actor_model.update_weights()

    if args.check_weight_update_equal:
        ray.get(rollout_manager.check_weights.remote(action="compare"))

    if args.offload_rollout:
        if GPU_MEMORY_TYPE_CUDA_GRAPH is not None:
            ray.get(rollout_manager.onload.remote(tags=[GPU_MEMORY_TYPE_CUDA_GRAPH]))
        ray.get(rollout_manager.onload.remote(tags=[GPU_MEMORY_TYPE_KV_CACHE]))

    # special case for eval-only
    if args.num_rollout == 0 and args.eval_interval is not None:
        ray.get(rollout_manager.eval.remote(rollout_id=0))

    def offload_train():
        if args.offload_train:
            if args.use_critic:
                critic_model.offload()
                if rollout_id >= args.num_critic_only_steps:
                    actor_model.offload()
            else:
                actor_model.offload()
        else:
            actor_model.clear_memory()

    def onload_rollout():
        if args.offload_rollout:
            ray.get(rollout_manager.onload.remote(tags=[GPU_MEMORY_TYPE_WEIGHTS]))

    # train loop.
    # note that for async training, one can change the position of the sync operation(ray.get).
    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        if args.eval_interval is not None and rollout_id == 0 and not args.skip_eval_before_train:
            ray.get(rollout_manager.eval.remote(rollout_id))

        rollout_data_ref = ray.get(rollout_manager.generate.remote(rollout_id))
        routing_info, dataset_original_index = extract_routing_info(extract_rollout_data(rollout_data_ref))
        save_routing_to_parquet(routing_info, dataset_original_index, rollout_id)
        if args.offload_rollout:
            ray.get(rollout_manager.offload.remote())

        if args.use_critic:
            critic_train_handle = critic_model.async_train(rollout_id, rollout_data_ref)
            if rollout_id >= args.num_critic_only_steps:
                ray.get(actor_model.async_train(rollout_id, rollout_data_ref))
            ray.get(critic_train_handle)
        else:
            ray.get(actor_model.async_train(rollout_id, rollout_data_ref))

        if should_run_periodic_action(rollout_id, args.save_interval, num_rollout_per_epoch, args.num_rollout):
            if (not args.use_critic) or (rollout_id >= args.num_critic_only_steps):
                actor_model.save_model(rollout_id, force_sync=rollout_id == args.num_rollout - 1)
            if args.use_critic:
                critic_model.save_model(rollout_id, force_sync=rollout_id == args.num_rollout - 1)
            if args.rollout_global_dataset:
                ray.get(rollout_manager.save.remote(rollout_id))

        offload_train()
        onload_rollout()
        actor_model.update_weights()

        if args.offload_rollout:
            if GPU_MEMORY_TYPE_CUDA_GRAPH is not None:
                ray.get(rollout_manager.onload.remote(tags=[GPU_MEMORY_TYPE_CUDA_GRAPH]))
            ray.get(rollout_manager.onload.remote(tags=[GPU_MEMORY_TYPE_KV_CACHE]))

        if should_run_periodic_action(rollout_id, args.eval_interval, num_rollout_per_epoch):
            ray.get(rollout_manager.eval.remote(rollout_id))

    ray.get(rollout_manager.dispose.remote())


if __name__ == "__main__":
    args = parse_args()
    train(args)
