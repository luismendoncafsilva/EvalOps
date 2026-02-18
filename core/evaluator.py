""" Evaluator module - LLM-as-Judge for scoring RAG answers."""
from typing import Dict, List
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
import time
import json
import re
from dotenv import load_dotenv

load_dotenv()


class Evaluator:
    """ LLM-as-Judge evaluator for RAG answers.
    Uses GPT-4o-mini to score answers on multiple quality dimensions. """

    def __init__(self, llm_model: str = "gpt-4o-mini", temperature: float = 0.0):
        """
        Initialize the evaluator.
        Args:
            model: OpenAI model to use for evaluation
            temperature: Temperature for evaluation (0.0 = deterministic) """
        
        self.llm_model = ChatOpenAI( model=llm_model, temperature=temperature )
    
    def _parse_json_response(self, response_text: str) -> Dict:
        """
        Safely parse JSON response from LLM, handling various formats.
        
        Args:
            response_text: Raw response text from LLM
            
        Returns:
            Dictionary with 'score' and 'reason' keys
        """
        try:
            # Try direct JSON parsing first
            result = json.loads(response_text.strip())
            return result
        except json.JSONDecodeError:
            pass
        
        # Try to extract JSON from markdown code blocks
        try:
            json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response_text, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group(1))
                return result
        except (json.JSONDecodeError, AttributeError):
            pass
        
        # Try to extract JSON object directly
        try:
            start_idx = response_text.find('{')
            end_idx = response_text.rfind('}') + 1
            if start_idx >= 0 and end_idx > start_idx:
                json_str = response_text[start_idx:end_idx]
                result = json.loads(json_str)
                return result
        except json.JSONDecodeError:
            pass
        
        # If all parsing fails, raise an error with details
        raise ValueError(f"Could not parse JSON from response: {response_text[:200]}")


    def evaluate_faithfulness(self, question: str, answer: str, context: str) -> Dict:
        """
        Evaluate if the answer is grounded in the retrieved context.
        
        Faithfulness = Is every claim in the answer supported by the context?
        
        Args:
            question: The user's question
            answer: The generated answer
            context: The retrieved context used to generate the answer
            
        Returns:
            Dictionary with:
                - score: Float from 0.0 (not faithful) to 1.0 (fully faithful)
                - reason: Explanation of the score
        """

        prompt_template = ChatPromptTemplate.from_template(
            """ You are an evaluation judge. Assess whether the answer is faithful to the provided context.
            Faithfulness means:
            - Every claim in the answer is directly supported by the context
            - No information is invented or assumed
            - No facts are added from outside knowledge 
            
            Context:
            {context}
            
            Question: {question}
            
            Answer: {answer}
            
            Evaluate the faithfulness on a scale of 0.0 to 1.0:
            - 1.0 = Perfectly faithful, every claim is directly from context
            - 0.7-0.9 = Mostly faithful, minor unsupported details
            - 0.4-0.6 = Partially faithful, some claims lack support
            - 0.0-0.3 = Unfaithful, major claims not supported by context
            
            Respond ONLY with this JSON format (no markdown, no code blocks):
            {{"score": 0.0-1.0, "reason": "brief explanation"}}""")
        
        prompt = prompt_template.format(question=question, answer=answer, context=context)
        response = self.llm_model.invoke(prompt)

        # Parse response with improved error handling
        try:
            result = self._parse_json_response(response.content.strip())
            score = float(result.get("score", 0.0))
            reason = result.get("reason", "")
            return {
                "score": score,
                "reason": reason
            }
        except Exception as e:
            print(f"⚠️ Faithfulness parsing error: {str(e)}")
            return { "score": 0.5, "reason": f"Evaluation error (defaulting to 0.5): {str(e)[:50]}" }
        
    def evaluate_relevance(self, question: str, context: str) -> Dict:
        """   
        Evaluate if the retrieved context is relevant to the question.
        
        Relevance = Does the context contain information needed to answer the question?
        
        Args:
            question: The user's question
            context: The retrieved context
            
        Returns:
            Dictionary with:
                - score: Float from 0.0 (not relevant) to 1.0 (highly relevant)
                - reason: Explanation of the score """

        prompt_template = ChatPromptTemplate.from_template(
            """ You are an evaluation judge. Assess whether the context is relevant to answering the question.

                Relevance means:
                - The context contains information needed to answer the question
                - The context is on-topic and useful
                - The context is not off-topic or irrelevant

                Context:
                {context}

                Question: {question}

                Evaluate the relevance on a scale of 0.0 to 1.0:
                - 1.0 = Highly relevant, context directly addresses the question
                - 0.7-0.9 = Mostly relevant, some useful information
                - 0.4-0.6 = Partially relevant, tangentially related
                - 0.0-0.3 = Not relevant, off-topic or useless

                Respond ONLY with this JSON format (no markdown, no code blocks):
                {{"score": 0.0-1.0, "reason": "brief explanation"}}""") 
        
        prompt = prompt_template.format(question=question, context=context)
        response = self.llm_model.invoke(prompt)
        
        # Parse response with improved error handling
        try:
            result = self._parse_json_response(response.content.strip())
            score = float(result.get("score", 0.5))
            reason = result.get("reason", "")
            return {
                "score": score,
                "reason": reason
            }
        except Exception as e:
            print(f"⚠️ Relevance parsing error: {str(e)}")
            return {"score": 0.5, "reason": f"Evaluation error (defaulting to 0.5): {str(e)[:50]}"}
        
    def evaluate_completeness(self, question: str, answer: str, required_facts: List[str] = None) -> Dict:
        """
        Evaluate if the answer fully addresses all aspects of the question.
        
        Completeness = Does the answer cover everything asked?
        
        Args:
            question: The user's question
            answer: The generated answer
            required_facts: Optional list of facts that should be in the answer
            
        Returns:
            Dictionary with:
                - score: Float from 0.0 (incomplete) to 1.0 (complete)
                - reason: Explanation of the score"""
        
        required_facts_text = ""
        if required_facts:
            required_facts_text = f"\n\nRequired facts to mention:\n" + "\n".join([f"- {fact}" for fact in required_facts])

        prompt_template = ChatPromptTemplate.from_template("""
        You are an evaluation judge. Assess whether the answer completely addresses the question.

        Completeness means:
        - All aspects of the question are addressed
        - No important information is missing
        - The answer is thorough and sufficient

        Question: {question}

        Answer: {answer}
        {required_facts_text}

        Evaluate the completeness on a scale of 0.0 to 1.0:
        - 1.0 = Complete, all aspects addressed thoroughly
        - 0.7-0.9 = Mostly complete, minor details missing
        - 0.4-0.6 = Partially complete, some aspects not addressed
        - 0.0-0.3 = Incomplete, major aspects missing

        Respond ONLY with this JSON format (no markdown, no code blocks):
        {{"score": 0.0-1.0, "reason": "brief explanation"}}""")
        
        prompt = prompt_template.format(
            question=question,
            answer=answer,
            required_facts_text=required_facts_text
        )
        response = self.llm_model.invoke(prompt)
        
        # Parse response with improved error handling
        try:
            result = self._parse_json_response(response.content.strip())
            score = float(result.get("score", 0.5))
            reason = result.get("reason", "")
            return {
                "score": score,
                "reason": reason
            }
        except Exception as e:
            print(f"⚠️ Completeness parsing error: {str(e)}")
            return {"score": 0.5, "reason": f"Evaluation error (defaulting to 0.5): {str(e)[:50]}"}
    
    def detect_hallucination(self, question: str, answer: str, context: str) -> Dict:
        """ Detect if the answer contains hallucinated information.
        
        Hallucination = Claims made in the answer that are NOT supported by context.
        
        Args:
            question: The user's question
            answer: The generated answer
            context: The retrieved context
            
        Returns:
            Dictionary with:
                - detected: 1 if hallucination found, 0 if not
                - reason: Explanation and specific hallucinated claims if found"""
        
        prompt_template = ChatPromptTemplate.from_template("""You are an evaluation judge. Detect if the answer contains hallucinated information.
        Hallucination means:
        - Claims made in the answer that are not supported by the context
        - Making up facts not in the context
        - Stating incorrect numbers, dates, or details
        - Adding information from outside knowledge not present in context
                            
        Context:
        {context}
                                                           
        Question: {question}
                                                           
        Answer: {answer}

        Carefully check if EVERY claim in the answer is supported by the context.

        Respond ONLY with this JSON format (no markdown, no code blocks):
        {{"detected": 0 or 1, "reason": "explanation of what was hallucinated, or why answer is faithful"}}

        Set "detected" to 1 if ANY hallucination is found, 0 if the answer is fully grounded.""")

         
        prompt = prompt_template.format(question=question, answer=answer, context=context)
        response = self.llm_model.invoke(prompt)
        
        # Parse response with improved error handling
        try:
            result = self._parse_json_response(response.content.strip())
            detected = int(result.get("detected", 0))
            reason = result.get("reason", "")
            return {
                "detected": detected,
                "reason": reason
            }
        except Exception as e:
            print(f"⚠️ Hallucination parsing error: {str(e)}")
            return {"detected": 0, "reason": f"Evaluation error (defaulting to no hallucination): {str(e)[:50]}"}
        
    def evaluate_all(
        self,
        question: str,
        answer: str,
        context: str,
        required_facts: List[str] = None
    ) -> Dict:
        """
        Run all evaluations and return complete results.
        
        This is the main method to use - it runs all 4 evaluations:
        1. Faithfulness
        2. Relevance
        3. Completeness
        4. Hallucination detection
        
        Args:
            question: The user's question
            answer: The generated answer
            context: The retrieved context (can be formatted string or list of docs)
            required_facts: Optional list of facts that should be in the answer
            
        Returns:
            Dictionary with all evaluation results
        """
        # If context is a list of Documents, format it
        if isinstance(context, list):
            context_text = "\n\n".join([
                f"Document {i+1}:\n{doc.page_content}"
                for i, doc in enumerate(context)
            ])
        else:
            context_text = context
        
        # Run all evaluations
        print("Evaluating faithfulness...")
        faithfulness = self.evaluate_faithfulness(question, answer, context_text)
        time.sleep(0.5)  # Small delay to avoid rate limits
        
        print("Evaluating relevance...")
        relevance = self.evaluate_relevance(question, context_text)
        time.sleep(0.5)
        
        print("Evaluating completeness...")
        completeness = self.evaluate_completeness(question, answer, required_facts)
        time.sleep(0.5)
        
        print("Detecting hallucinations...")
        hallucination = self.detect_hallucination(question, answer, context_text)
        time.sleep(0.5)
        
        # Combine results
        return {
            "faithfulness_score": faithfulness["score"],
            "faithfulness_reason": faithfulness["reason"],
            "relevance_score": relevance["score"],
            "relevance_reason": relevance["reason"],
            "completeness_score": completeness["score"],
            "completeness_reason": completeness["reason"],
            "hallucination_detected": hallucination["detected"],
            "hallucination_reason": hallucination["reason"]
        }
