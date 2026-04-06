# ═══════════════════════════════════════════════════════════════════════════════
# ==================== 依赖导入模块 ====================
# ═══════════════════════════════════════════════════════════════════════════════
import os
import re
import json
import time
import copy
import math
import hashlib
import logging
from enum import Enum
from datetime import datetime
from typing import List, Tuple, Dict, Any, Optional

import jieba
import numpy as np
import requests
from docx import Document
from transformers import AutoTokenizer
from rank_bm25 import BM25Okapi
from FlagEmbedding import FlagReranker
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, HnswConfigDiff

# ═══════════════════════════════════════════════════════════════════════════════
# ==================== 日志配置 ====================
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.ERROR)
logging.getLogger("httpcore").setLevel(logging.ERROR)
logging.getLogger("openai").setLevel(logging.ERROR)

# ═══════════════════════════════════════════════════════════════════════════════
# ==================== 配置类与加载 ====================
class RAGConfig:
    """
    核心配置类， 集中管理所有参数，加载自文件
    """
    def __init__(self, config_path: str):
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        # 路径相关
        self.docx_path = cfg["paths"]["docx_path"]
        self.structured_path = cfg["paths"]["structured_path"]
        self.final_chunks_path = cfg["paths"]["final_chunks_path"]
        self.embeddings_path = cfg["paths"]["embeddings_path"]
        self.context_prompt_path = cfg["paths"]["context_prompt_path"]
        self.generation_result_path = cfg["paths"]["generation_result_path"]
        self.tokenizer_path = cfg["paths"]["tokenizer_path"]
        self.reranker_model_path = cfg["paths"]["reranker_model_path"]
        self.user_dict_path = cfg["paths"]["user_dict_path"]

        # Embedding相关
        self.embedding_model_url = cfg["embedding"]["model_url"]
        self.embedding_model_name = cfg["embedding"]["model_name"]
        self.embedding_batch_size = cfg["embedding"]["batch_size"]
        self.embedding_max_length = cfg["embedding"]["max_length"]

        # Qdrant相关
        self.qdrant_url = cfg["qdrant"]["url"]
        self.qdrant_collection = cfg["qdrant"]["collection_name"]
        self.qdrant_vector_dim = cfg["qdrant"]["vector_dim"]

        # 分块配置
        self.max_chunk_tokens = cfg["chunking"]["max_chunk_tokens"]
        self.overlap = cfg["chunking"]["overlap"]
        self.chunk_max_chars = cfg["chunking"]["max_chars_per_chunk"]
        self.chunk_min_chars = cfg["chunking"]["min_chars_per_chunk"]

        # 检索配置
        self.retrieval_top_k = cfg["retrieval"]["top_k"]
        self.retrieval_alpha = cfg["retrieval"]["alpha"]

        # 重排配置
        self.rerank_top_k = cfg["reranking"]["top_k"]
        self.rerank_batch_size = cfg["reranking"]["batch_size"]
        self.rerank_use_fp16 = cfg["reranking"]["use_fp16"]
        self.rerank_normalize = cfg["reranking"]["normalize"]
        self.rerank_device = cfg["reranking"]["device"]

        # 上下文构建相关
        cb = cfg["context_building"]
        self.context_max_chars = cb["max_context_chars"]
        self.context_chunk_max_chars = cb["max_chars_per_chunk"]
        self.context_chunk_min_chars = cb["min_chars_per_chunk"]
        self.context_max_prompt_chars = cb["max_prompt_chars"]
        self.context_dedup_by_doc_id = cb["dedup_by_doc_id"]
        self.context_dedup_by_text_hash = cb["dedup_by_text_hash"]
        self.context_include_metadata = cb["include_metadata"]
        self.context_include_scores = cb["include_scores"]
        self.context_force_ref_index = cb["force_reference_index"]
        self.context_system_prompt = cb["system_prompt"]
        self.context_answer_instruction = cb["answer_instruction"]

        # 生成相关
        gen = cfg["generation"]
        self.generator_type = gen["generator_type"]
        self.vllm_api_url = gen["vllm"]["api_url"]
        self.vllm_model_name = gen["vllm"]["model_name"]
        self.api_url = gen["api"]["api_url"]
        self.api_key = gen["api"]["api_key"]
        self.gen_max_new_tokens = gen["max_new_tokens"]
        self.gen_temperature = gen["temperature"]
        self.gen_do_sample = gen["do_sample"]
        self.gen_top_p = gen["top_p"]
        self.gen_enable_citation_extract = gen["enable_citation_extract"]

        # Pipeline控制
        pipe = cfg["pipeline"]
        self.run_ingest = pipe["run_ingest"]
        self.run_query = pipe["run_query"]
        self.default_query = pipe["default_query"]

        # 兜底答案
        self.default_fallback_answer = cfg["fallback"]["default_answer"]


# ═══════════════════════════════════════════════════════════════════════════════
# ==================== 工具函数模块 (注：未改动内容只细微格式调整) ====================
_tokenizer = None

def get_tokenizer(tokenizer_path: str):
    """
    延迟加载 tokenizer， 接收路径参数，避免全局依赖
    """
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path,
            trust_remote_code=True,
            local_files_only=True,
            use_fast=False
        )
    return _tokenizer

def count_tokens(text: str, tokenizer_path: str) -> int:
    """
    统计文本的 token 数，传入tokenizer_path
    """
    if not text:
        return 0
    tokenizer = get_tokenizer(tokenizer_path)
    return len(tokenizer.encode(text, add_special_tokens=False))

def save_to_json(data, output_path):
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def clean_text(text: str) -> str:
    text = normalize_whitespace(text)
    text = re.sub(r"\u200b|\ufeff|\xa0", " ", text)
    return text.strip()

def truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    truncated = text[:max_chars].rstrip()
    candidates = [
        truncated.rfind("\n\n"),
        truncated.rfind("\n"),
        truncated.rfind("。"),
        truncated.rfind("！"),
        truncated.rfind("？"),
        truncated.rfind(". "),
        truncated.rfind(";"),
        truncated.rfind("；"),
        truncated.rfind("，"),
        truncated.rfind(", "),
        truncated.rfind(" ")
    ]
    candidates = [pos for pos in candidates if pos >= int(max_chars * 0.6)]
    if candidates:
        cut_pos = max(candidates)
        truncated = truncated[:cut_pos + 1].rstrip()
    return truncated + " ...(已截断)"

def text_hash(text: str) -> str:
    return hashlib.md5(normalize_whitespace(text).encode("utf-8")).hexdigest()

def estimate_text_tokens(text: str) -> int:
    chinese_chars = len(re.findall(r"[\u4e00-\u9fff]", text))
    other_chars = len(re.sub(r"[\u4e00-\u9fff]", "", text))
    return chinese_chars + math.ceil(other_chars / 4)

def force_split_by_chars(text, max_chars=200):
    if not text:
        return []
    return [text[i:i + max_chars] for i in range(0, len(text), max_chars)]

# ═══════════════════════════════════════════════════════════════════════════════
# ==================== 以下模块均封装至 RAGSystem 类内部，方便参数注入与复用 ================
class GeneratorType(Enum):
    VLLM = "vllm"
    API = "api"

class RAGSystem:
    """
    将整个RAG逻辑封装为类，统一持有配置，便于agent调用与测试
    """
    def __init__(self, config: RAGConfig):
        self.cfg = config
        self._tokenizer = None
        # 全局分词器初始化
        self._init_jieba()
        # Qdrant客户端
        self.qdrant_client = QdrantClient(url=self.cfg.qdrant_url)
        # 缓存chunks（id->payload）
        self.chunks = None
        self.chunk_ids = None
        self.bm25 = None
        self.reranker = None

    # ==================== 结巴分词器初始化 ====================
    def _init_jieba(self):
        if self.cfg.user_dict_path and os.path.exists(self.cfg.user_dict_path):
            jieba.load_userdict(self.cfg.user_dict_path)

# ================================================================
#                   一、文档解析模块 Parsing
# ================================================================
    @staticmethod
    def extract_formatted_text(paragraph):
        formatted = []
        for run in paragraph.runs:
            item = {'text': run.text}
            if run.bold is not None:
                item['bold'] = run.bold
            if run.italic is not None:
                item['italic'] = run.italic
            if run.font.size is not None:
                item['font_size'] = run.font.size.pt
            if run.text.strip():
                formatted.append(item)
        return formatted

    def parse_docx_structured(self, docx_path: str):
        doc = Document(docx_path)
        result = []
        current_section = None
        current_subsection = None
        current_subsubsection = None
        for para in doc.paragraphs:
            style = para.style.name if para.style else ''
            text = para.text.strip()
            if not text:
                continue
            if style.startswith('Heading 1') or style.startswith('标题 1'):
                current_section = text
                current_subsection = None
                current_subsubsection = None
                result.append({
                    'level': 1,
                    'title': text,
                    'section': current_section,
                    'subsection': None,
                    'subsubsection': None,
                    'content': None,
                    'formatted': self.extract_formatted_text(para)
                })
            elif style.startswith('Heading 2') or style.startswith('标题 2'):
                current_subsection = text
                current_subsubsection = None
                result.append({
                    'level': 2,
                    'title': text,
                    'section': current_section,
                    'subsection': current_subsection,
                    'subsubsection': None,
                    'content': None,
                    'formatted': self.extract_formatted_text(para)
                })
            elif style.startswith('Heading 3') or style.startswith('标题 3'):
                current_subsubsection = text
                result.append({
                    'level': 3,
                    'title': text,
                    'section': current_section,
                    'subsection': current_subsection,
                    'subsubsection': current_subsubsection,
                    'content': None,
                    'formatted': self.extract_formatted_text(para)
                })
            else:
                result.append({
                    'level': 0,
                    'title': None,
                    'section': current_section,
                    'subsection': current_subsection,
                    'subsubsection': current_subsubsection,
                    'content': text,
                    'formatted': self.extract_formatted_text(para)
                })
        return result

# ================================================================
#     二、分块模块 Chunking（结构切分+多标点递归切分+overlap控制）
# ================================================================
    def structure_split(self, structured_data):
        max_chunk_tokens = self.cfg.max_chunk_tokens
        chunks = []
        current_chunk = {
            'level': None,
            'section': None,
            'subsection': None,
            'subsubsection': None,
            'content': [],
            'tokens': 0
        }
        for item in structured_data:
            if item['level'] > 0:
                if current_chunk['content']:
                    chunks.append(current_chunk)
                current_chunk = {
                    'level': item['level'],
                    'section': item['section'],
                    'subsection': item['subsection'],
                    'subsubsection': item.get('subsubsection'),
                    'content': [item['title']],
                    'tokens': count_tokens(item['title'], self.cfg.tokenizer_path)
                }
            else:
                if item['content'] is None:
                    continue
                text_tokens = count_tokens(item['content'], self.cfg.tokenizer_path)
                if current_chunk['tokens'] + text_tokens > max_chunk_tokens:
                    if current_chunk['content']:
                        chunks.append(current_chunk)
                    current_chunk = {
                        'level': 0,
                        'section': item['section'],
                        'subsection': item['subsection'],
                        'subsubsection': item.get('subsubsection'),
                        'content': [item['content']],
                        'tokens': text_tokens
                    }
                else:
                    current_chunk['content'].append(item['content'])
                    current_chunk['tokens'] += text_tokens
        if current_chunk['content']:
            chunks.append(current_chunk)
        return chunks

    @staticmethod
    def split_text_by_punctuation(text, max_tokens=500, tokenizer_path=None):
        if not text:
            return []
        parts = re.split(r'(?<=[。！？；])', text)
        parts = [p.strip() for p in parts if p.strip()]
        result = []
        for part in parts:
            if count_tokens(part, tokenizer_path) <= max_tokens:
                result.append(part)
                continue
            subparts = re.split(r'(?<=[，：])', part)
            subparts = [sp.strip() for sp in subparts if sp.strip()]
            for sub in subparts:
                if count_tokens(sub, tokenizer_path) <= max_tokens:
                    result.append(sub)
                else:
                    result.extend(force_split_by_chars(sub, max_chars=200))
        return result

    def recursive_split(self, text, max_tokens=500, overlap=3):
        tokens = count_tokens(text, self.cfg.tokenizer_path)
        if tokens <= max_tokens:
            return [text]
        sentences = self.split_text_by_punctuation(text, max_tokens=max_tokens, tokenizer_path=self.cfg.tokenizer_path)
        chunks = []
        current = []
        current_tokens = 0
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            sent_tokens = count_tokens(sent, self.cfg.tokenizer_path)
            if current_tokens + sent_tokens > max_tokens:
                if current:
                    chunks.append(''.join(current))
                overlap_sents = current[-overlap:] if overlap > 0 else []
                new_current = overlap_sents + [sent]
                while len(new_current) > 1 and sum(count_tokens(s, self.cfg.tokenizer_path) for s in new_current) > max_tokens:
                    new_current.pop(0)
                current = new_current
                current_tokens = sum(count_tokens(s, self.cfg.tokenizer_path) for s in current)
            else:
                current.append(sent)
                current_tokens += sent_tokens
        if current:
            chunks.append(''.join(current))
        return chunks

    def generate_chunks_with_metadata(self, structured_chunks, doc_source=""):
        final_chunks = []
        chunk_id = 0
        for struct_chunk in structured_chunks:
            text = struct_chunk.get('content_text') or '\n'.join(struct_chunk.get('content', []))
            sub_chunks = self.recursive_split(text, max_tokens=self.cfg.max_chunk_tokens, overlap=self.cfg.overlap)
            for sub_text in sub_chunks:
                chunk_id += 1
                metadata = {
                    'chunk_id': chunk_id,
                    'section': struct_chunk.get('section'),
                    'subsection': struct_chunk.get('subsection'),
                    'subsubsection': struct_chunk.get('subsubsection'),
                    'level': struct_chunk.get('level'),
                    'source': doc_source,
                    'tokens': count_tokens(sub_text, self.cfg.tokenizer_path),
                    'char_count': len(sub_text)
                }
                final_chunks.append({
                    'id': chunk_id,
                    'text': sub_text,
                    'metadata': metadata
                })
        return final_chunks
# ================================================================
#              三、向量化 vLLM Embedding（BGE-M3）
# ================================================================
    def request_embeddings(self, batch_texts: List[str]) -> List[List[float]]:
        url = f"{self.cfg.embedding_model_url.rstrip('/')}/v1/embeddings"
        payload = {
            "model": self.cfg.embedding_model_name,
            "input": batch_texts,
            "encoding_format": "float"
        }
        response = requests.post(url, json=payload, timeout=300)
        response.raise_for_status()
        result = response.json()
        sorted_data = sorted(result["data"], key=lambda x: x.get("index", 0))
        return [item["embedding"] for item in sorted_data]

    def build_embedding_text(self, chunk):
        metadata = chunk.get("metadata", {})
        parts = []
        if metadata.get("section"):
            parts.append(f"章节：{metadata['section']}")
        if metadata.get("subsection"):
            parts.append(f"小节：{metadata['subsection']}")
        if metadata.get("subsubsection"):
            parts.append(f"子节：{metadata['subsubsection']}")
        parts.append(f"正文：{chunk.get('text', '')}")
        return "\n".join(parts)

    def vectorize_chunks(self, input_chunks: List[Dict]) -> List[Dict]:
        print("连接 vLLM 推理服务...")
        texts = [self.build_embedding_text(chunk) for chunk in input_chunks]
        print("开始生成向量...")
        dense_vectors = []
        for i in range(0, len(texts), self.cfg.embedding_batch_size):
            batch_texts = texts[i:i + self.cfg.embedding_batch_size]
            try:
                batch_vectors = self.request_embeddings(batch_texts)
                dense_vectors.extend(batch_vectors)
            except Exception as e:
                print(f"向量生成失败: {e}")
                raise
        dense_vectors = np.asarray(dense_vectors, dtype=np.float32)
        if len(dense_vectors) != len(input_chunks):
            raise ValueError("向量数量与 chunk 数量不符")
        for chunk, vec in zip(input_chunks, dense_vectors):
            chunk["embedding"] = vec.tolist()
        if len(dense_vectors) > 0:
            print(f"向量维度: {len(dense_vectors[0])}, 数量: {len(input_chunks)}")
        else:
            print("未生成任何向量")
        return input_chunks

    def save_embeddings(self, output_chunks: List[Dict], output_path: str):
        output = {
            "meta": {
                "embedding_model": "bge-m3",
                "embedding_type": "dense_vecs",
                "embedding_dim": len(output_chunks[0]["embedding"]) if output_chunks else 0,
                "batch_size": self.cfg.embedding_batch_size,
                "max_length": self.cfg.embedding_max_length,
                "vllm_service": self.cfg.embedding_model_url,
                "created_at": datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            },
            "chunks": output_chunks
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        print(f"已保存向量化结果：{output_path}")
# ================================================================
#             四、数据存入向量库 Qdrant （本地 Docker）
# ================================================================
    def init_qdrant(self):
        existing = [c.name for c in self.qdrant_client.get_collections().collections]
        if self.cfg.qdrant_collection in existing:
            print(f"Qdrant 集合已存在: {self.cfg.qdrant_collection}")
            return
        self.qdrant_client.create_collection(
            collection_name=self.cfg.qdrant_collection,
            vectors_config=VectorParams(size=self.cfg.qdrant_vector_dim, distance=Distance.COSINE),
            hnsw_config=HnswConfigDiff(m=16, ef_construct=100)
        )
        print(f"已创建 Qdrant 集合: {self.cfg.qdrant_collection}")

    def upload_chunks_to_qdrant(self, chunks: List[Dict]):
        points = []
        for chunk in chunks:
            point_id = int(chunk["id"])
            points.append(PointStruct(
                id=point_id,
                vector=chunk["embedding"],
                payload={
                    "text": chunk["text"],
                    "section": chunk["metadata"].get("section"),
                    "subsection": chunk["metadata"].get("subsection"),
                    "subsubsection": chunk["metadata"].get("subsubsection"),
                    "tokens": chunk["metadata"].get("tokens"),
                    "source": chunk["metadata"].get("source"),
                    "chunk_id": chunk["metadata"].get("chunk_id")
                }
            ))
        self.qdrant_client.upload_points(
            collection_name=self.cfg.qdrant_collection,
            points=points,
            batch_size=64,
            wait=True
        )
        print(f"已上传 {len(points)} 个 chunks 到 Qdrant")
# ================================================================
#        五、检索模块 Retrieval（稠密+bm25加权融合，中医词典）
# ================================================================
    def _load_all_chunks(self) -> Dict[Any, Dict]:
        chunks = {}
        offset = None
        while True:
            points, offset = self.qdrant_client.scroll(
                collection_name=self.cfg.qdrant_collection,
                limit=1000,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )
            for p in points:
                chunks[p.id] = p.payload
            if offset is None:
                break
        return chunks

    def _tokenize(self, text: str) -> List[str]:
        return [t.strip() for t in jieba.cut(text) if t.strip()]

    def _build_bm25_index(self):
        texts = [ch.get("text", "") for ch in self.chunks.values()]
        tokenized = [self._tokenize(t) for t in texts]
        return BM25Okapi(tokenized)

    def _encode_query(self, query: str) -> List[float]:
        url = f"{self.cfg.embedding_model_url}/v1/embeddings"
        payload = {
            "model": self.cfg.embedding_model_name,
            "input": [query],
            "encoding_format": "float"
        }
        response = requests.post(url, json=payload, timeout=300)
        response.raise_for_status()
        result = response.json()
        data = sorted(result["data"], key=lambda x: x.get("index", 0))
        if not data:
            raise ValueError("vLLM embeddings 返回空结果")
        return data[0]["embedding"]

    def dense_retrieve(self, query: str, top_k=50) -> List[Tuple[Any, float]]:
        query_vec = self._encode_query(query)
        # 根据client版本调用方法
        if hasattr(self.qdrant_client, "query_points"):
            res = self.qdrant_client.query_points(
                collection_name=self.cfg.qdrant_collection,
                query=query_vec,
                limit=top_k,
                with_payload=False,
                with_vectors=False
            )
            points = getattr(res, "points", res)
            return [(p.id, float(p.score)) for p in points]
        else:
            res = self.qdrant_client.search(
                collection_name=self.cfg.qdrant_collection,
                query_vector=query_vec,
                limit=top_k
            )
            return [(p.id, float(p.score)) for p in res]

    def sparse_retrieve(self, query: str, top_k=50) -> List[Tuple[Any, float]]:
        tokens = self._tokenize(query)
        scores = self.bm25.get_scores(tokens)
        indices = np.argsort(scores)[::-1][:top_k]
        return [(self.chunk_ids[i], float(scores[i])) for i in indices]

    @staticmethod
    def _normalize_scores(results):
        if not results:
            return {}
        scores = [s for _, s in results]
        max_s, min_s = max(scores), min(scores)
        eps = 1e-9
        if abs(max_s - min_s) < eps:
            return {doc_id: 0.5 for doc_id, _ in results}
        return {
            doc_id: (score - min_s) / (max_s - min_s + eps)
            for doc_id, score in results
        }

    def weighted_fuse(self, dense_results, sparse_results, top_k=50, alpha=0.5):
        if not (0 <= alpha <= 1):
            raise ValueError("alpha需在0到1之间")
        dense_norm = self._normalize_scores(dense_results)
        sparse_norm = self._normalize_scores(sparse_results)
        all_ids = set(dense_norm.keys()).union(set(sparse_norm.keys()))
        merged = {}
        for _id in all_ids:
            merged[_id] = alpha * dense_norm.get(_id, 0.0) + (1 - alpha) * sparse_norm.get(_id, 0.0)
        return sorted(merged.items(), key=lambda x: x[1], reverse=True)[:top_k]

    def hybrid_retrieve(self, query, top_k=50, alpha=0.5) -> List[Tuple[Any, float]]:
        dense_res = self.dense_retrieve(query, top_k=top_k)
        sparse_res = self.sparse_retrieve(query, top_k=top_k)
        return self.weighted_fuse(dense_res, sparse_res, top_k=top_k, alpha=alpha)

    def format_candidates(self, query, ranked_results):
        candidates = []
        for rank, (chunk_id, score) in enumerate(ranked_results, 1):
            chunk = self.chunks.get(chunk_id, {})
            candidates.append({
                "rank": rank,
                "chunk_id": chunk_id,
                "doc_id": chunk_id,
                "score": round(float(score), 6),
                "text": chunk.get("text", ""),
                "section": chunk.get("section"),
                "subsection": chunk.get("subsection"),
                "subsubsection": chunk.get("subsubsection"),
                "source": chunk.get("source")
            })
        return {
            "query": query,
            "total_candidates": len(candidates),
            "candidates": candidates
        }

    def retrieve(self, query: str):
        final_query = query
        if self.chunks is None or self.bm25 is None:
            self.chunks = self._load_all_chunks()
            self.chunk_ids = list(self.chunks.keys())
            self.bm25 = self._build_bm25_index()
        ranked = self.hybrid_retrieve(final_query, top_k=self.cfg.retrieval_top_k, alpha=self.cfg.retrieval_alpha)
        return self.format_candidates(final_query, ranked)
# ================================================================
#               六、重排模块 Rerank（Cross-Encoder）
# ================================================================
    def get_reranker(self):
        if self.reranker is None:
            logger.info(f"加载重排模型: {self.cfg.reranker_model_path} | FP16={self.cfg.rerank_use_fp16} | device={self.cfg.rerank_device}")
            try:
                if self.cfg.rerank_device:
                    self.reranker = FlagReranker(self.cfg.reranker_model_path, use_fp16=self.cfg.rerank_use_fp16, device=self.cfg.rerank_device)
                else:
                    self.reranker = FlagReranker(self.cfg.reranker_model_path, use_fp16=self.cfg.rerank_use_fp16)
                logger.info("重排模型加载成功")
            except TypeError:
                logger.warning("FlagEmbedding版本不支持device参数，自动回退")
                self.reranker = FlagReranker(self.cfg.reranker_model_path, use_fp16=self.cfg.rerank_use_fp16)
            except Exception as e:
                logger.error(f"重排模型加载失败: {e}")
                raise
        return self.reranker

    def rerank_candidates(
        self,
        query: str,
        candidates_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        candidates = candidates_data.get("candidates", [])
        reranker = self.get_reranker()
        safe_candidates = []
        pairs = []
        for c in candidates:
            text = c.get("text", "")
            if not text or not isinstance(text, str):
                continue
            item = copy.deepcopy(c)
            if "score" in item and "retrieval_score" not in item:
                item["retrieval_score"] = item["score"]
            safe_candidates.append(item)
            pairs.append([query, text])
        if not safe_candidates:
            logger.warning("无有效候选，跳过重排")
            return {
                "query": query,
                "model_path": self.cfg.reranker_model_path,
                "top_k": self.cfg.rerank_top_k,
                "total_candidates_before_rerank": 0,
                "total_candidates_after_rerank": 0,
                "candidates": []
            }
        try:
            raw_scores = reranker.compute_score(
                pairs,
                batch_size=self.cfg.rerank_batch_size,
                normalize=self.cfg.rerank_normalize
            )
        except Exception as e:
            logger.error(f"重排推理失败，降级返回：{e}")
            fallback = safe_candidates[:self.cfg.rerank_top_k]
            for i, c in enumerate(fallback, 1):
                c["rerank_score"] = None
                c["rerank_rank"] = i
            return {
                "query": query,
                "model_path": self.cfg.reranker_model_path,
                "top_k": self.cfg.rerank_top_k,
                "total_candidates_before_rerank": len(safe_candidates),
                "total_candidates_after_rerank": len(fallback),
                "candidates": fallback
            }
        if not isinstance(raw_scores, list):
            raw_scores = [raw_scores]
        for c, s in zip(safe_candidates, raw_scores):
            c["rerank_score"] = round(float(s), 6)
        reranked = sorted(
            safe_candidates,
            key=lambda x: x.get("rerank_score", float("-inf")),
            reverse=True
        )[:self.cfg.rerank_top_k]
        for i, c in enumerate(reranked, 1):
            c["rerank_rank"] = i
        logger.info(f"重排完成，输出top_k={len(reranked)}")
        return {
            "query": query,
            "model_path": self.cfg.reranker_model_path,
            "top_k": self.cfg.rerank_top_k,
            "total_candidates_before_rerank": len(safe_candidates),
            "total_candidates_after_rerank": len(reranked),
            "candidates": reranked
        }
# ================================================================
#             七、Prompt工程：上下文构建 Context Building
# ================================================================
    def build_context(self, query: str, candidates: List[Dict[str, Any]], top_k=5) -> Dict[str, Any]:
        # 参考原ProductionContextBuilder代码，简写实现，参数都从cfg读取
        max_context_chars = self.cfg.context_max_chars
        max_chars_per_chunk = self.cfg.context_chunk_max_chars
        min_chars_per_chunk = self.cfg.context_chunk_min_chars
        max_prompt_chars = self.cfg.context_max_prompt_chars
        dedup_by_doc_id = self.cfg.context_dedup_by_doc_id
        dedup_by_text_hash = self.cfg.context_dedup_by_text_hash
        include_metadata = self.cfg.context_include_metadata
        include_scores = self.cfg.context_include_scores
        force_reference_index = self.cfg.context_force_ref_index
        system_prompt = self.cfg.context_system_prompt.strip()
        answer_instruction = self.cfg.context_answer_instruction.strip()

        # 准备候选文本，去重，选取符合字符限制部分
        prepared = []
        for candidate in candidates:
            text = candidate.get("text", "")
            if not isinstance(text, str):
                continue
            cleaned = clean_text(text)
            if len(cleaned) < min_chars_per_chunk:
                continue
            truncated = truncate_text(cleaned, max_chars_per_chunk)
            item = copy.deepcopy(candidate)
            item["text"] = truncated
            item["_text_hash"] = text_hash(cleaned)
            if "retrieval_score" not in item and "score" in item:
                item["retrieval_score"] = item["score"]
            prepared.append(item)
        prepared.sort(
            key=lambda x: (
                x.get("rerank_rank", 1e9),
                -(x.get("rerank_score") if x.get("rerank_score") is not None else float("-inf"))
            )
        )

        # 去重
        deduped = []
        seen_doc_ids = set()
        seen_hashes = set()
        for c in prepared:
            doc_id = c.get("doc_id")
            h = c.get("_text_hash")
            if dedup_by_doc_id and doc_id and doc_id in seen_doc_ids:
                continue
            if dedup_by_text_hash and h and h in seen_hashes:
                continue
            if dedup_by_doc_id and doc_id:
                seen_doc_ids.add(doc_id)
            if dedup_by_text_hash and h:
                seen_hashes.add(h)
            deduped.append(c)

        # 选取符合上下文大小限制
        selected = []
        used_chars = 0
        for c in deduped:
            if len(selected) >= top_k:
                break
            text = c.get("text", "")
            remaining = max_context_chars - used_chars
            if remaining <= 0:
                break
            use_text = text if len(text) <= remaining else truncate_text(text, remaining)
            if len(clean_text(use_text)) < min_chars_per_chunk:
                break
            item = copy.deepcopy(c)
            item["text"] = use_text
            selected.append(item)
            used_chars += len(use_text)

        # 构造Context Blocks
        blocks = []
        for i, c in enumerate(selected, 1):
            b = {
                "index": i,
                "text": c.get("text", "")
            }
            if include_metadata:
                md_keys = ["doc_id", "chunk_id", "title", "source", "section", "page", "url", "file_path"]
                b["metadata"] = {k: c.get(k) for k in md_keys if c.get(k) is not None}
            if include_scores:
                b["scores"] = {
                    "retrieval_score": c.get("retrieval_score"),
                    "rerank_score": c.get("rerank_score"),
                    "rerank_rank": c.get("rerank_rank")
                }
            blocks.append(b)

        # 组装Prompt
        references = []
        if blocks:
            for b in blocks:
                idx = b.get("index")
                pref = f"[{idx}] " if force_reference_index else ""
                meta = b.get("metadata", {})
                meta_str = " | ".join(f"{k}={v}" for k, v in meta.items()) if meta else ""
                if meta_str:
                    references.append(f"{pref}元信息：{meta_str}")
                references.append(f"{pref}内容：{b.get('text', '').strip()}\n")
            references_str = "\n".join(references)
        else:
            references_str = "无"

        prompt = (
            f"{system_prompt}\n\n"
            f"问题：\n{query.strip()}\n\n"
            f"参考资料：\n{references_str}\n\n"
            f"{answer_instruction}"
        )

        # 长度限制（简单截断）
        if len(prompt) > max_prompt_chars:
            logger.warning("Prompt长度超限，执行压缩")
            allowed_ref_len = max(300, max_prompt_chars - (len(system_prompt) + len(query) + len(answer_instruction) + 200))
            avg_len = max(120, allowed_ref_len // max(1, len(blocks)))
            # 截断块文本
            for b in blocks:
                b["text"] = truncate_text(b.get("text", ""), avg_len)
            # 重新组装参考资料
            references = []
            if blocks:
                for b in blocks:
                    idx = b.get("index")
                    pref = f"[{idx}] " if force_reference_index else ""
                    meta = b.get("metadata", {})
                    meta_str = " | ".join(f"{k}={v}" for k, v in meta.items()) if meta else ""
                    if meta_str:
                        references.append(f"{pref}元信息：{meta_str}")
                    references.append(f"{pref}内容：{b.get('text', '').strip()}\n")
                references_str = "\n".join(references)
            else:
                references_str = "无"
            prompt = (
                f"{system_prompt}\n\n问题：\n{query.strip()}\n\n参考资料：\n"
                + references_str
                + "\n\n" + answer_instruction
            )
            # 裁剪至限制
            if len(prompt) > max_prompt_chars:
                prompt = prompt[:max_prompt_chars]

        return {
            "query": query,
            "context_blocks": blocks,
            "prompt": prompt,
            "stats": {
                "input_candidates": len(candidates),
                "prepared_candidates": len(prepared),
                "deduped_candidates": len(deduped),
                "selected_candidates": len(selected),
                "context_chars": sum(len(b.get("text", "")) for b in blocks),
                "estimated_prompt_tokens": estimate_text_tokens(prompt),
            }
        }
# ================================================================
#           八、生成模块 Generation（vLLM与API统一接口）
# ================================================================
    @staticmethod
    def extract_citation_indices(answer: str) -> List[int]:
        if not answer:
            return []
        return sorted(set(int(x) for x in re.findall(r"\[(\d+)\]", answer)))

    @staticmethod
    def build_citations_from_indices(indices: List[int], context_blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        idx_map = {
            b.get("index"): b
            for b in context_blocks
            if isinstance(b.get("index"), int)
        }
        citations = []
        for i in indices:
            block = idx_map.get(i)
            if block:
                citations.append({
                    "index": i,
                    "metadata": block.get("metadata", {}),
                    "preview": block.get("text", "")[:200].replace("\n", " ")
                })
        return citations

    def build_fallback_result(self, query, prompt, model_path, context_blocks, reason):
        current_time = int(time.time())
        return {
            "query": query,
            "prompt": prompt,
            "model_path": model_path,
            "answer": self.cfg.default_fallback_answer,
            "citations": [],
            "citation_indices": [],
            "finish_reason": "fallback",
            "success": False,
            "error": reason,
            "context_block_count": len(context_blocks),
            "generated_at": current_time,
            "stats": {
                "success": False,
                "finish_reason": "fallback",
                "context_block_count": len(context_blocks),
                "citation_count": 0,
                "generated_at": current_time
            }
        }

    # vLLM接口
    class vLLMAPIGenerator:
        def __init__(self, api_url: str, model_name: str):
            self.api_url = api_url.rstrip("/")
            self.model_name = model_name
            self.completion_url = f"{self.api_url}/v1/completions"
            logger.info(f"初始化 vLLM API 生成器，URL: {self.api_url}，模型: {model_name}")

        def generate(self, prompt, query, context_blocks,
                     max_new_tokens=1024, temperature=0.2, do_sample=False,
                     top_p=0.9, enable_citation_extract=True, fallback_builder=None):
            if not prompt.strip() or not query.strip():
                raise ValueError("prompt 和 query不能为空")
            try:
                payload = {
                    "model": self.model_name,
                    "prompt": prompt,
                    "max_tokens": max_new_tokens,
                    "temperature": temperature if do_sample else 0,
                    "top_p": top_p if do_sample else 1.0,
                    "stop": None,
                    "frequency_penalty": 0.0,
                    "presence_penalty": 0.0
                }
                response = requests.post(
                    self.completion_url,
                    json=payload,
                    timeout=300
                )
                response.raise_for_status()
                result_data = response.json()
                if not result_data.get("choices"):
                    logger.warning("vLLM API 返回空 choices")
                    return fallback_builder(
                        query=query, prompt=prompt, model_path=self.model_name,
                        context_blocks=context_blocks, reason="API 返回空 choices"
                    )
                answer = result_data["choices"][0].get("text", "").strip()
                if not answer:
                    logger.warning("vLLM API 返回空答案")
                    return fallback_builder(
                        query=query, prompt=prompt, model_path=self.model_name,
                        context_blocks=context_blocks, reason="空答案"
                    )
                citation_indices = RAGSystem.extract_citation_indices(answer) if enable_citation_extract else []
                citations = RAGSystem.build_citations_from_indices(citation_indices, context_blocks)
                current_time = int(time.time())
                result = {
                    "query": query,
                    "prompt": prompt,
                    "model_path": self.model_name,
                    "answer": answer,
                    "citations": citations,
                    "citation_indices": citation_indices,
                    "finish_reason": result_data["choices"][0].get("finish_reason", "stop"),
                    "success": True,
                    "error": None,
                    "context_block_count": len(context_blocks),
                    "generated_at": current_time,
                    "stats": {
                        "success": True,
                        "finish_reason": result_data["choices"][0].get("finish_reason", "stop"),
                        "context_block_count": len(context_blocks),
                        "citation_count": len(citations),
                        "generated_at": current_time
                    }
                }
                logger.info(f"生成完成，引用数: {len(citations)}")
                return result
            except requests.exceptions.RequestException as e:
                logger.error(f"vLLM API 请求失败: {e}")
                return fallback_builder(
                    query=query, prompt=prompt, model_path=self.model_name,
                    context_blocks=context_blocks, reason=f"API 请求失败: {str(e)}"
                )
            except Exception as e:
                logger.error(f"生成失败: {e}")
                return fallback_builder(
                    query=query, prompt=prompt, model_path=self.model_name,
                    context_blocks=context_blocks, reason=str(e)
                )

    # 通用API接口
    class LLMAPIGenerator:
        def __init__(self, api_url: str, api_key: str):
            self.api_url = api_url.rstrip("/")
            self.api_key = api_key
            logger.info(f"初始化 LLM API 生成器，URL: {api_url}")

        def generate(self, prompt, query, context_blocks,
                     max_new_tokens=1024, temperature=0.2, do_sample=False,
                     top_p=0.9, enable_citation_extract=True, fallback_builder=None):
            if not prompt.strip() or not query.strip():
                raise ValueError("prompt 和 query不能为空")
            try:
                payload = {
                    "prompt": prompt,
                    "max_tokens": max_new_tokens,
                    "temperature": temperature if do_sample else 0,
                    "top_p": top_p if do_sample else 1.0,
                    "query": query,
                }
                headers = {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                }
                response = requests.post(
                    self.api_url,
                    headers=headers,
                    json=payload,
                    timeout=300
                )
                response.raise_for_status()
                result_data = response.json()
                answer = result_data.get("result", "").strip()
                if not answer:
                    logger.warning("LLM API 返回空答案")
                    return fallback_builder(
                        query=query, prompt=prompt, model_path=self.api_url,
                        context_blocks=context_blocks, reason="空答案"
                    )
                citation_indices = RAGSystem.extract_citation_indices(answer) if enable_citation_extract else []
                citations = RAGSystem.build_citations_from_indices(citation_indices, context_blocks)
                current_time = int(time.time())
                result = {
                    "query": query,
                    "prompt": prompt,
                    "model_path": self.api_url,
                    "answer": answer,
                    "citations": citations,
                    "citation_indices": citation_indices,
                    "finish_reason": result_data.get("finish_reason", "stop"),
                    "success": True,
                    "error": None,
                    "context_block_count": len(context_blocks),
                    "generated_at": current_time,
                    "stats": {
                        "success": True,
                        "finish_reason": result_data.get("finish_reason", "stop"),
                        "context_block_count": len(context_blocks),
                        "citation_count": len(citations),
                        "generated_at": current_time,
                    }
                }
                logger.info(f"生成完成，引用数: {len(citations)}")
                return result
            except requests.exceptions.RequestException as e:
                logger.error(f"LLM API 请求失败: {e}")
                return fallback_builder(
                    query=query, prompt=prompt, model_path=self.api_url,
                    context_blocks=context_blocks, reason=f"API 请求失败: {str(e)}"
                )
            except Exception as e:
                logger.error(f"生成失败: {e}")
                return fallback_builder(
                    query=query, prompt=prompt, model_path=self.api_url,
                    context_blocks=context_blocks, reason=str(e)
                )

    def create_generator(self):
        if self.cfg.generator_type == GeneratorType.VLLM.value:
            return self.vLLMAPIGenerator(
                api_url=self.cfg.vllm_api_url,
                model_name=self.cfg.vllm_model_name
            )
        elif self.cfg.generator_type == GeneratorType.API.value:
            return self.LLMAPIGenerator(
                api_url=self.cfg.api_url,
                api_key=self.cfg.api_key
            )
        else:
            raise ValueError(f"不支持的生成器类型: {self.cfg.generator_type}")

    def generate_answer(self, context_payload: Dict[str, Any]) -> Dict[str, Any]:
        generator = self.create_generator()
        # 传递降级函数参数
        return generator.generate(
            prompt=context_payload.get("prompt", ""),
            query=context_payload.get("query", ""),
            context_blocks=context_payload.get("context_blocks", []),
            max_new_tokens=self.cfg.gen_max_new_tokens,
            temperature=self.cfg.gen_temperature,
            do_sample=self.cfg.gen_do_sample,
            top_p=self.cfg.gen_top_p,
            enable_citation_extract=self.cfg.gen_enable_citation_extract,
            fallback_builder=self.build_fallback_result
        )

# ================================================================
#                整体流程控制：入库+查询 Orchestrator
# ================================================================
    def ingest(self):
        """
        执行入库流程
        """
        print("=" * 60)
        print("开始执行入库流程")
        print("=" * 60)
        # 文档解析
        structured_data = self.parse_docx_structured(self.cfg.docx_path)
        save_to_json(structured_data, self.cfg.structured_path)
        print(f"已保存结构化结果：{self.cfg.structured_path}")

        # 分块
        structured_chunks = self.structure_split(structured_data)
        final_chunks = self.generate_chunks_with_metadata(
            structured_chunks,
            doc_source=os.path.basename(self.cfg.docx_path)
        )
        save_to_json(final_chunks, self.cfg.final_chunks_path)
        print(f"已保存分块结果：{self.cfg.final_chunks_path}")

        # 向量化
        embeddings = self.vectorize_chunks(final_chunks)
        self.save_embeddings(embeddings, self.cfg.embeddings_path)

        # 写入向量库
        self.init_qdrant()
        self.upload_chunks_to_qdrant(embeddings)

        return {
            "structured_data": structured_data,
            "structured_chunks": structured_chunks,
            "final_chunks": final_chunks,
            "embeddings": embeddings
        }

    def query(self, query_text: str):
        """
        执行查询流程
        """
        print("=" * 60)
        print("开始执行查询流程")
        print("=" * 60)
        # 检索
        results = self.retrieve(query_text)

        # 重排
        reranked_results = self.rerank_candidates(
            query=results["query"],
            candidates_data=results
        )
        print("=" * 50)
        print("重排结果：")
        print("=" * 50)
        print(json.dumps(reranked_results, ensure_ascii=False, indent=2))

        # 上下文构建
        context_result = self.build_context(
            query=reranked_results["query"],
            candidates=reranked_results["candidates"],
            top_k=self.cfg.rerank_top_k
        )
        print("=" * 50)
        print("构建的Prompt：")
        print("=" * 50)
        print(context_result["prompt"])
        print("\n" + "=" * 50)
        print("统计信息：")
        print("=" * 50)
        print(f"输入候选数: {context_result['stats']['input_candidates']}")
        print(f"选中候选数: {context_result['stats']['selected_candidates']}")
        print(f"上下文总字符: {context_result['stats']['context_chars']}")
        print(f"估算Token数: {context_result['stats']['estimated_prompt_tokens']}")

        with open(self.cfg.context_prompt_path, "w", encoding="utf-8") as f:
            json.dump(context_result, f, ensure_ascii=False, indent=2)

        # 生成
        generation_result = self.generate_answer(context_result)

        print("=" * 60)
        print("生成统计信息:")
        print("=" * 60)
        for key, value in generation_result.get("stats", {}).items():
            print(f"  {key}: {value}")
        print("\n" + "=" * 60)
        print("生成的 Prompt:")
        print("=" * 60)
        print(generation_result.get("prompt", ""))
        print("\n" + "=" * 60)
        print("生成的答案:")
        print("=" * 60)
        print(generation_result.get("answer", ""))
        print("\n" + "=" * 60)
        print("引用信息:")
        print("=" * 60)
        for citation in generation_result.get("citations", []):
            print(f"[{citation['index']}] {citation['preview']}")

        with open(self.cfg.generation_result_path, "w", encoding="utf-8") as f:
            json.dump(generation_result, f, ensure_ascii=False, indent=2)
        print(f"\n已保存到 {self.cfg.generation_result_path}")

        return {
            "retrieve_result": results,
            "reranked_result": reranked_results,
            "context_result": context_result,
            "generation_result": generation_result
        }

    def run_full_pipeline(self, query: Optional[str] = None):
        ingest_result = None
        query_result = None
        if self.cfg.run_ingest:
            ingest_result = self.ingest()
        if self.cfg.run_query:
            run_query_text = query or self.cfg.default_query
            query_result = self.query(run_query_text)
        return {
            "ingest_result": ingest_result,
            "query_result": query_result
        }

# ================================================================
#                           主程序入口
# ================================================================
if __name__ == "__main__":
    # 从配置文件加载
    config_file = "RAG_config.json"  
    config = RAGConfig(config_file)
    system = RAGSystem(config)
    config.default_query = "心阳虚证的病因病机是什么？"
    # 运行全流程，query为空则使用默认查询
    results = system.run_full_pipeline()