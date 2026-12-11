"""数据集导入与重新载入：解析文件、记录内容摘要、给出时间单位提案。"""
from __future__ import annotations

import hashlib
import uuid

from ..core.analysis import read_chirp, read_data, read_ufs
from .errors import ProjectError
from .model import Dataset
from .units import propose_time_unit


def _parse(content: bytes, filename: str):
    if filename.lower().endswith(".ufs"):
        try:
            return read_ufs(content, filename)
        except ValueError as exc:
            raise ProjectError(f"{filename}：{exc}") from exc
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            text = content.decode(encoding)
        except UnicodeDecodeError:
            continue
        try:
            return read_data(text, filename)
        except ValueError as exc:
            raise ProjectError(f"{filename}：{exc}") from exc
    raise ProjectError(f"{filename}：文件编码无法识别")


def import_dataset(content: bytes, filename: str, *,
                   group_unit: str | None = None) -> Dataset:
    data = _parse(content, filename)
    proposal = propose_time_unit(data, declared=getattr(data, "time_unit", None),
                                 group=group_unit)
    return Dataset(
        dataset_id=uuid.uuid4().hex,
        source_filename=filename,
        content_sha256=hashlib.sha256(content).hexdigest(),
        data=data,
        time_unit=proposal.unit,
        unit_source=proposal.source,
        unit_evidence=proposal.evidence,
        unit_confirmed=proposal.confirmed,
    )


def reload_dataset(dataset: Dataset, content: bytes, filename: str) -> Dataset:
    """同名文件重新导入：保留数据集 ID 与已确认单位，只替换内容。

    内容摘要变化会让引用该数据集的拟合记录过期（计划 5.4 情形一）。
    """
    data = _parse(content, filename)
    declared = getattr(data, "time_unit", None)
    if declared:
        proposal = propose_time_unit(data, declared=declared)
        dataset.time_unit, dataset.unit_source = proposal.unit, proposal.source
        dataset.unit_confirmed, dataset.unit_evidence = True, proposal.evidence
    elif dataset.unit_confirmed:
        dataset.unit_evidence = {**dataset.unit_evidence,
                                 "reloaded_without_declaration": True}
    else:
        proposal = propose_time_unit(data)
        dataset.time_unit, dataset.unit_source = proposal.unit, proposal.source
        dataset.unit_evidence = proposal.evidence
    dataset.source_filename = filename
    dataset.content_sha256 = hashlib.sha256(content).hexdigest()
    dataset.data = data
    return dataset


def set_chirp(dataset: Dataset, content: bytes, degree: int = 0) -> None:
    """读入啁啾点并按数据集波长轴插值；原文与摘要进入配方，之后可只改插值方式。

    摘要取解码后的文本：同一份啁啾点无论带不带 BOM、换行如何，都得到同一个签名。
    """
    if not hasattr(dataset.data, "wavelength"):
        raise ProjectError("只有矩阵数据集可以设置啁啾")
    try:
        text = content.decode("utf-8-sig")
        dataset.chirp = read_chirp(text, dataset.data.wavelength, degree)
    except (UnicodeDecodeError, ValueError) as exc:
        raise ProjectError(f"啁啾文件无法读取：{exc}") from exc
    dataset.recipe.chirp_text = text
    dataset.recipe.chirp_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
    dataset.recipe.chirp_degree = int(degree)
