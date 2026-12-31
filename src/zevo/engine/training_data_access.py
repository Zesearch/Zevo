"""Verify prepared data on a replacement compute route before allocating GPUs.

Infrastructure identity is not storage identity. A new contract can change CPU,
GPU or scheduler settings, or point to a host where the same data was migrated.
The API checks provenance only; bounded remote I/O belongs in stage preparation.
"""
from __future__ import annotations

import asyncio
import re
import shlex
import subprocess
from pathlib import Path, PurePosixPath

from sqlalchemy import select

from zevo.contracts.infrastructure import InfrastructureDeviceInfo
from zevo.db import Ticket, WorkProduct
from zevo.engine.remote_training_data import load_remote_dataset_receipt
from zevo.engine.remote_transfer import ssh_base_args


async def verify_dataset_on_device(info: InfrastructureDeviceInfo, receipt) -> None:
    """Read in bounded chunks on the destination; return only a SHA-256 digest."""
    script = """import hashlib, os, signal, stat, sys
signal.alarm(120)
with open(sys.argv[1], 'rb') as stream:
    if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
        raise ValueError('dataset must be a regular file')
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
        digest.update(chunk)
print('ZEVO_DATA_SHA256=' + digest.hexdigest())
"""
    command = [*ssh_base_args(info.ssh), f"{info.ssh.user}@{info.ssh.host}",
               "python3 -c " + shlex.quote(script) + " " + shlex.quote(receipt.dataset_path)]
    try:
        result = await asyncio.to_thread(
            subprocess.run, command, capture_output=True, text=True, timeout=150,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError("Cannot verify Training data on the selected infrastructure; "
                         "check access or finish migrating the prepared data before retrying") from exc
    matches = re.findall(r"^ZEVO_DATA_SHA256=([0-9a-f]{64})$", result.stdout, re.MULTILINE)
    if result.returncode != 0 or matches != [receipt.dataset_sha256]:
        raise ValueError("Training data on the selected infrastructure is missing, unreadable "
                         "or differs from the verified Data artifact; migrate the exact file "
                         "to its registered path before retrying, or prepare a new Data artifact")


async def validate_training_data_device(
    db, *, run_id: str, data_ticket, train_inputs: dict, data_product,
    verify_remote: bool = False,
) -> None:
    source = (data_ticket.inputs or {}).get("device_info") or {}
    target = (train_inputs or {}).get("device_info") or {}
    if not source.get("source_ticket_id") or source.get("source_ticket_id") == target.get("source_ticket_id"):
        return  # unchanged contracts and legacy/local Data keep their existing checks
    if data_ticket.run_id != run_id or data_ticket.agent_id != "data":
        raise ValueError("Training data must belong to this Run")
    if (data_product is None or data_product.ticket_id != data_ticket.id
            or data_product.role != "training_dataset"):
        raise ValueError("Changing infrastructure requires a verified Training data artifact")
    meta = data_product.meta or {}
    if meta.get("location") != "remote" or not meta.get("remote_data_receipt_path"):
        raise ValueError("Changing infrastructure requires a verified remote Data receipt")
    receipt = load_remote_dataset_receipt(meta["remote_data_receipt_path"])
    if (receipt.data_signature != meta.get("data_signature")
            or receipt.dataset_path != data_product.path
            or not PurePosixPath(receipt.dataset_path).is_absolute()
            or any(c in receipt.dataset_path for c in ("\x00", "\n", "\r"))):
        raise ValueError("Remote Data receipt does not match the bound Training artifact")
    owner = await db.get(Ticket, str(target.get("source_ticket_id") or ""))
    if (owner is None or owner.run_id != run_id or owner.agent_id != "infrastructure"
            or owner.status != "succeeded" or (owner.payload or {}).get("purpose") != "train"):
        raise ValueError("Replacement infrastructure must be a successful Train contract in this Run")
    query = select(WorkProduct).where(WorkProduct.ticket_id == owner.id, WorkProduct.role == "device_info")
    if target.get("work_product_id"):
        query = query.where(WorkProduct.id == target["work_product_id"])
    product = (await db.scalars(query.order_by(WorkProduct.created_at.desc()).limit(1))).first()
    if product is None or (target.get("path") and target["path"] != product.path):
        raise ValueError("Replacement device binding must name its registered device_info artifact")
    try:
        info = InfrastructureDeviceInfo.model_validate_json(Path(product.path).read_text())
    except (OSError, ValueError) as exc:
        raise ValueError("Replacement device_info is unavailable or invalid") from exc
    if info.run_id != run_id or info.ticket_id != owner.id or info.purpose != "train":
        raise ValueError("Replacement device_info identity does not match this Run and infrastructure")
    if verify_remote:
        await verify_dataset_on_device(info, receipt)
