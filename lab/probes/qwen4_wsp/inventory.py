"""Q4-Q0: public metadata only, no tensor payload or GPU model loading."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from huggingface_hub import HfApi, hf_hub_download

from engine.moe_inventory import inventory

MODEL = "Qwen/Qwen4-35B-A3B"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--revision",default="main")
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    api = HfApi()
    revision = api.model_info(MODEL,revision=args.revision).sha
    if not isinstance(revision,str) or not re.fullmatch(r"[a-f0-9]{40}",revision):
        raise ValueError("unresolved model revision")
    print("Q4_Q0_REVISION",revision,flush=True)
    def read(name):
        raw = Path(hf_hub_download(MODEL,name,revision=revision)).read_bytes()
        (args.out/name).write_bytes(raw)
        return json.loads(raw),hashlib.sha256(raw).hexdigest()
    config,cfg_sha = read("config.json")
    index,index_sha = read("model.safetensors.index.json")
    weight_map = index["weight_map"]
    # Hugging Face's header-only metadata API uses HTTP range requests.
    metadata = api.get_safetensors_metadata(MODEL,revision=revision)
    if metadata.weight_map != weight_map:
        raise ValueError("index and metadata weight map mismatch")
    headers = {shard:{name:dict(shape=list(info.shape),dtype=info.dtype)
                       for name,info in entry.tensors.items()}
               for shard,entry in metadata.files_metadata.items()}
    report = inventory(config,weight_map,headers)
    report.update(model=MODEL,revision=revision,config_sha256=cfg_sha,index_sha256=index_sha,
                  verdict="STRUCTURE_VERIFIED",shards_inspected=len(headers))
    if (report["num_layers"],report["num_experts"],report["top_k"],
        report["hidden_size"],report["intermediate_size"]) != (40,256,8,2048,512):
        raise ValueError("released Qwen4 geometry differs from registered expectation")
    (args.out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="banks"},indent=2),flush=True)


if __name__=="__main__":
    main()
