"""
Evaluation module for assessing RAG system performance.
"""

import logging
import json
import pandas as pd
from typing import List, Dict, Any, Tuple
from evaluate import load
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import precision_score, recall_score, f1_score

from .rag_chain import RAGChain

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGEvaluator:
    """Evaluates RAG system performance using various metrics."""
    
    def __init__(self, rag_chain: RAGChain):
        """
        Initialize the evaluator.
        
        Args:
            rag_chain: RAGChain instance to evaluate
        """
        self.rag_chain = rag_chain
        self.rouge = None
        self.bleu = None
        
        try:
            self.rouge = load("rouge")
        except Exception as e:
            logger.warning(f"Could not load ROUGE metric: {e}")
        
        try:
            self.bleu = load("bleu")
        except Exception as e:
            logger.warning(f"Could not load BLEU metric: {e}")
    
    def evaluate_single_query(
        self, 
        question: str, 
        expected_answer: str = None,
        k: int = 5
    ) -> Dict[str, Any]:
        """
        Evaluate a single query.
        
        Args:
            question: The question to ask
            expected_answer: Expected answer for comparison
            k: Number of documents to retrieve
            
        Returns:
            Dictionary with evaluation metrics
        """
        try:
            # Get answer from RAG system
            result = self.rag_chain.query(question, k=k)
            
            evaluation = {
                "question": question,
                "generated_answer": result["answer"],
                "retrieved_documents": result["retrieved_count"],
                "sources_count": len(result.get("sources", [])),
                "has_error": "error" in result,
                "context_length": len(result.get("context", ""))
            }
            
            # Add retrieval quality metrics
            if result.get("sources"):
                similarity_scores = [source["similarity_score"] for source in result["sources"]]
                evaluation.update({
                    "avg_similarity": np.mean(similarity_scores),
                    "max_similarity": np.max(similarity_scores),
                    "min_similarity": np.min(similarity_scores)
                })
            
            # Add generation quality metrics if expected answer provided
            if expected_answer:
                evaluation["expected_answer"] = expected_answer
                
                # ROUGE scores
                if self.rouge:
                    try:
                        rouge_scores = self.rouge.compute(
                            predictions=[result["answer"]],
                            references=[expected_answer]
                        )
                        evaluation["rouge_1"] = rouge_scores["rouge1"]
                        evaluation["rouge_2"] = rouge_scores["rouge2"]
                        evaluation["rouge_l"] = rouge_scores["rougeL"]
                    except Exception as e:
                        logger.warning(f"ROUGE computation failed: {e}")
                
                # BLEU score
                if self.bleu:
                    try:
                        bleu_score = self.bleu.compute(
                            predictions=[result["answer"]],
                            references=[expected_answer]
                        )
                        evaluation["bleu"] = bleu_score["bleu"]
                    except Exception as e:
                        logger.warning(f"BLEU computation failed: {e}")
                
                # Word-level metrics
                evaluation.update(self._compute_word_metrics(
                    result["answer"], expected_answer
                ))
                
                # Semantic similarity (using embeddings)
                evaluation["semantic_similarity"] = self._compute_semantic_similarity(
                    result["answer"], expected_answer
                )
            
            return evaluation
            
        except Exception as e:
            logger.error(f"Error evaluating query: {str(e)}")
            return {
                "question": question,
                "error": str(e),
                "has_error": True
            }
    
    def evaluate_dataset(
        self, 
        test_data: List[Dict[str, str]],
        k: int = 5
    ) -> Dict[str, Any]:
        """
        Evaluate on a dataset of question-answer pairs.
        
        Args:
            test_data: List of dictionaries with 'question' and 'answer' keys
            k: Number of documents to retrieve
            
        Returns:
            Dictionary with aggregated evaluation metrics
        """
        logger.info(f"Evaluating on {len(test_data)} test cases...")
        
        results = []
        for i, item in enumerate(test_data):
            logger.info(f"Evaluating {i+1}/{len(test_data)}: {item['question'][:50]}...")
            
            result = self.evaluate_single_query(
                item["question"],
                item.get("answer"),
                k=k
            )
            results.append(result)
        
        # Aggregate results
        return self._aggregate_results(results)
    
    def evaluate_retrieval_quality(
        self, 
        queries: List[str], 
        k: int = 5
    ) -> Dict[str, Any]:
        """
        Evaluate retrieval quality metrics.
        
        Args:
            queries: List of query strings
            k: Number of documents to retrieve
            
        Returns:
            Dictionary with retrieval metrics
        """
        retrieval_metrics = {
            "total_queries": len(queries),
            "avg_documents_retrieved": 0,
            "avg_similarity_score": 0,
            "similarity_distribution": [],
            "no_results_count": 0
        }
        
        all_similarities = []
        
        for query in queries:
            try:
                similar_docs = self.rag_chain.get_similar_documents(query, k=k)
                
                if not similar_docs:
                    retrieval_metrics["no_results_count"] += 1
                    continue
                
                similarities = [doc["similarity_score"] for doc in similar_docs]
                all_similarities.extend(similarities)
                
            except Exception as e:
                logger.error(f"Error evaluating retrieval for query: {e}")
        
        if all_similarities:
            retrieval_metrics.update({
                "avg_similarity_score": np.mean(all_similarities),
                "max_similarity": np.max(all_similarities),
                "min_similarity": np.min(all_similarities),
                "std_similarity": np.std(all_similarities),
                "similarity_distribution": np.histogram(all_similarities, bins=10)[0].tolist()
            })
        
        return retrieval_metrics
    
    def _compute_word_metrics(
        self, 
        generated: str, 
        expected: str
    ) -> Dict[str, float]:
        """Compute word-level evaluation metrics."""
        gen_words = set(generated.lower().split())
        exp_words = set(expected.lower().split())
        
        if not exp_words:
            return {"word_recall": 0, "word_precision": 0, "word_f1": 0}
        
        # Word overlap
        overlap = gen_words.intersection(exp_words)
        
        recall = len(overlap) / len(exp_words) if exp_words else 0
        precision = len(overlap) / len(gen_words) if gen_words else 0
        f1 = 2 * (recall * precision) / (recall + precision) if (recall + precision) > 0 else 0
        
        return {
            "word_recall": recall,
            "word_precision": precision,
            "word_f1": f1,
            "word_overlap": len(overlap),
            "generated_word_count": len(gen_words),
            "expected_word_count": len(exp_words)
        }
    
    def _compute_semantic_similarity(
        self, 
        generated: str, 
        expected: str
    ) -> float:
        """Compute semantic similarity using embeddings."""
        try:
            # Generate embeddings for both texts
            gen_embedding = self.rag_chain.embeddings.embed_query(generated)
            exp_embedding = self.rag_chain.embeddings.embed_query(expected)
            
            # Compute cosine similarity
            similarity = cosine_similarity(
                [gen_embedding], 
                [exp_embedding]
            )[0][0]
            
            return float(similarity)
            
        except Exception as e:
            logger.warning(f"Could not compute semantic similarity: {e}")
            return 0.0
    
    def _aggregate_results(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Aggregate evaluation results."""
        if not results:
            return {"error": "No results to aggregate"}
        
        # Filter out error results
        valid_results = [r for r in results if not r.get("has_error", False)]
        
        if not valid_results:
            return {"error": "No valid results found"}
        
        aggregated = {
            "total_queries": len(results),
            "valid_queries": len(valid_results),
            "error_rate": (len(results) - len(valid_results)) / len(results),
            "avg_documents_retrieved": np.mean([r["retrieved_documents"] for r in valid_results]),
            "avg_sources_count": np.mean([r["sources_count"] for r in valid_results]),
            "avg_context_length": np.mean([r["context_length"] for r in valid_results])
        }
        
        # Add metrics that depend on expected answers
        results_with_answers = [r for r in valid_results if "expected_answer" in r]
        
        if results_with_answers:
            # ROUGE scores
            rouge_1_scores = [r.get("rouge_1", 0) for r in results_with_answers if "rouge_1" in r]
            rouge_2_scores = [r.get("rouge_2", 0) for r in results_with_answers if "rouge_2" in r]
            rouge_l_scores = [r.get("rouge_l", 0) for r in results_with_answers if "rouge_l" in r]
            
            if rouge_1_scores:
                aggregated.update({
                    "avg_rouge_1": np.mean(rouge_1_scores),
                    "std_rouge_1": np.std(rouge_1_scores),
                    "max_rouge_1": np.max(rouge_1_scores),
                    "min_rouge_1": np.min(rouge_1_scores)
                })
            
            if rouge_2_scores:
                aggregated.update({
                    "avg_rouge_2": np.mean(rouge_2_scores),
                    "std_rouge_2": np.std(rouge_2_scores)
                })
            
            if rouge_l_scores:
                aggregated.update({
                    "avg_rouge_l": np.mean(rouge_l_scores),
                    "std_rouge_l": np.std(rouge_l_scores)
                })
            
            # Word-level metrics
            word_recalls = [r.get("word_recall", 0) for r in results_with_answers if "word_recall" in r]
            word_precisions = [r.get("word_precision", 0) for r in results_with_answers if "word_precision" in r]
            word_f1s = [r.get("word_f1", 0) for r in results_with_answers if "word_f1" in r]
            
            if word_recalls:
                aggregated.update({
                    "avg_word_recall": np.mean(word_recalls),
                    "avg_word_precision": np.mean(word_precisions),
                    "avg_word_f1": np.mean(word_f1s)
                })
            
            # Semantic similarity
            semantic_similarities = [r.get("semantic_similarity", 0) for r in results_with_answers if "semantic_similarity" in r]
            if semantic_similarities:
                aggregated.update({
                    "avg_semantic_similarity": np.mean(semantic_similarities),
                    "std_semantic_similarity": np.std(semantic_similarities)
                })
        
        return aggregated


def create_sample_test_data() -> List[Dict[str, str]]:
    """Create sample test data for evaluation."""
    return [
        {
            "question": "What is RAG?",
            "answer": "RAG (Retrieval-Augmented Generation) combines retrieval and generation to improve Large Language Models by providing relevant context from external documents."
        },
        {
            "question": "How does RAG work?",
            "answer": "RAG works by first retrieving relevant documents using vector similarity search, then using an LLM to generate answers based on the retrieved context."
        },
        {
            "question": "What are the benefits of RAG?",
            "answer": "RAG reduces hallucinations, improves answer accuracy, enables knowledge-intensive tasks without fine-tuning, and provides source citations."
        },
        {
            "question": "What is the retrieval component in RAG?",
            "answer": "The retrieval component uses vector databases like FAISS for semantic search to find relevant document chunks based on query embeddings."
        },
        {
            "question": "What is the generation component in RAG?",
            "answer": "The generation component uses Large Language Models to generate natural language answers based on the retrieved context and the user's question."
        }
    ]


def run_comprehensive_evaluation(rag_chain: RAGChain) -> Dict[str, Any]:
    """Run a comprehensive evaluation of the RAG system."""
    logger.info("Starting comprehensive evaluation...")
    
    evaluator = RAGEvaluator(rag_chain)
    
    # Create test data
    test_data = create_sample_test_data()
    
    # Evaluate on test dataset
    dataset_results = evaluator.evaluate_dataset(test_data)
    
    # Evaluate retrieval quality
    queries = [item["question"] for item in test_data]
    retrieval_results = evaluator.evaluate_retrieval_quality(queries)
    
    # Combine results
    comprehensive_results = {
        "dataset_evaluation": dataset_results,
        "retrieval_evaluation": retrieval_results,
        "evaluation_timestamp": pd.Timestamp.now().isoformat(),
        "system_info": rag_chain.get_system_info()
    }
    
    logger.info("Comprehensive evaluation completed")
    return comprehensive_results


def save_evaluation_results(results: Dict[str, Any], filepath: str) -> bool:
    """Save evaluation results to a JSON file."""
    try:
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        logger.info(f"Evaluation results saved to {filepath}")
        return True
    except Exception as e:
        logger.error(f"Error saving evaluation results: {e}")
        return False


def load_evaluation_results(filepath: str) -> Dict[str, Any]:
    """Load evaluation results from a JSON file."""
    try:
        with open(filepath, 'r') as f:
            results = json.load(f)
        logger.info(f"Evaluation results loaded from {filepath}")
        return results
    except Exception as e:
        logger.error(f"Error loading evaluation results: {e}")
        return {}


def print_evaluation_summary(results: Dict[str, Any]) -> None:
    """Print a summary of evaluation results."""
    print("\n" + "="*60)
    print("RAG SYSTEM EVALUATION SUMMARY")
    print("="*60)
    
    if "dataset_evaluation" in results:
        dataset = results["dataset_evaluation"]
        print(f"\n📊 Dataset Evaluation:")
        print(f"  Total Queries: {dataset.get('total_queries', 'N/A')}")
        print(f"  Valid Queries: {dataset.get('valid_queries', 'N/A')}")
        print(f"  Error Rate: {dataset.get('error_rate', 0):.2%}")
        print(f"  Avg Documents Retrieved: {dataset.get('avg_documents_retrieved', 0):.1f}")
        
        if "avg_rouge_1" in dataset:
            print(f"\n📝 Generation Quality:")
            print(f"  ROUGE-1: {dataset['avg_rouge_1']:.3f}")
            print(f"  ROUGE-2: {dataset.get('avg_rouge_2', 0):.3f}")
            print(f"  ROUGE-L: {dataset.get('avg_rouge_l', 0):.3f}")
            print(f"  Word F1: {dataset.get('avg_word_f1', 0):.3f}")
            print(f"  Semantic Similarity: {dataset.get('avg_semantic_similarity', 0):.3f}")
    
    if "retrieval_evaluation" in results:
        retrieval = results["retrieval_evaluation"]
        print(f"\n🔍 Retrieval Quality:")
        print(f"  Total Queries: {retrieval.get('total_queries', 'N/A')}")
        print(f"  Avg Similarity Score: {retrieval.get('avg_similarity_score', 0):.3f}")
        print(f"  No Results Count: {retrieval.get('no_results_count', 0)}")
    
    print("\n" + "="*60)


if __name__ == "__main__":
    # Example usage
    from .rag_chain import create_rag_chain
    
    # Create RAG chain and load sample data
    rag = create_rag_chain()
    rag.load_documents(use_sample_data=True)
    
    # Run evaluation
    results = run_comprehensive_evaluation(rag)
    
    # Print summary
    print_evaluation_summary(results)
    
    # Save results
    save_evaluation_results(results, "evaluation_results.json")
