"""
Database module for storing evaluation runs and results.
"""

from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text, ForeignKey, JSON
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from datetime import datetime

# Base class for all database models
Base = declarative_base()

class EvalRun(Base):
    __tablename__ = 'eval_runs'
    
    # Primary key (unique identifier for each evaluation run)
    id = Column(Integer, primary_key=True)

    # Name of the evaluation run 
    name = Column(String, nullable=False)

    # Timestamp of when the evaluation run was created
    created_at = Column(DateTime, default=datetime.utcnow)

    config = Column(JSON)

    # AVG metrics across all questions
    avg_faithfulness = Column(Float)
    avg_relevance = Column(Float)
    avg_completeness = Column(Float)
    hallucination_rate = Column(Float)

    # Performance status
    total_queries = Column(Integer)
    avg_latency = Column(Float)
    total_tokens = Column(Integer)

    # Relationship: One run can have many results
    results = relationship("EvalResult", back_populates="run", cascade="all, delete-orphan")


class EvalResult(Base):
    """
    Stores the result of evaluating ONE question.
    Each EvalRun contains multiple EvalResults.
    """
    __tablename__ = 'eval_results'
    
    # Primary Key
    id = Column(Integer, primary_key=True)

    # Which run does this belong to?
    run_id = Column(Integer, ForeignKey('eval_runs.id'), nullable=False)

    # The question being evaluated
    question = Column(Text, nullable=False)

    # What documents were retrieved?
    retrieved_context = Column(JSON)

    # The model's answer to the question
    answer = Column(Text, nullable=False)

    # Grounded truth (if available)
    reference_answer = Column(Text)

    # scores scaled 0-1
    faithfulness_score = Column(Float)
    relevance_score = Column(Float)
    completeness_score = Column(Float)
    hallucination_detected = Column(Integer)  # Changed from Text to Integer

    # Performance for this specific query
    latency = Column(Float)
    tokens_used = Column(Integer)

    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationship: Each result belongs to one run
    run = relationship("EvalRun", back_populates="results")

class Database:
    """  
    Manages database operations.
    Provides easy functions to create runs, add results, and query data."""

    def __init__(self, db_path='evalops.db'):
        """ Initialize database connection """
        self.db_path = db_path

        # Create the database engine (connects to sqlite file)
        self.engine = create_engine(f'sqlite:///{self.db_path}', echo=True)

        # Create all tables if they don't exist
        Base.metadata.create_all(self.engine)

        # Session factory (creates database sessions)
        self.SessionLocal = sessionmaker(bind=self.engine)

    def get_session(self):
        """Get a new database session (like opening a connection)."""
        return self.SessionLocal()
    
    def create_eval_run(self, name, config):
        """
        Create a new evaluation run.
        
        Args:
            name: Name for this run (e.g., "Baseline Test")
            config: Dictionary with settings (model, temperature, etc.)
        
        Returns:
            The created EvalRun object
        """
        session = self.get_session()
        try:
            run = EvalRun(
                name=name,
                config=config,
                total_queries=0,
                avg_latency=0.0,
                total_tokens=0
            )
            session.add(run)
            session.commit()
            session.refresh(run)  # Get the auto-generated ID
            return run
        finally:
            session.close()
    
    def add_eval_result(self, run_id, result_data):
        """ Add a single evaluation result to a run.
        
        Args:
            run_id: ID of the run this result belongs to
            result_data: Dictionary with all result fields
                Example: {
                    'question': 'What is our return policy?',
                    'answer': '30 days...',
                    'faithfulness_score': 0.9,
                    ...
                }
        
        Returns:
            The created EvalResult object """
        
        session = self.get_session()
        try:
            result = EvalResult(run_id=run_id, **result_data)
            session.add(result)
            session.commit()
            session.refresh(result)
            return result
        finally:
            session.close()
    
    def update_run_metrics(self, run_id):
        """ Calculate and update aggregate metrics for a run.
        
        This computes averages across all results:
        - Average faithfulness, relevance, completeness
        - Hallucination rate (percentage)
        - Average latency and total tokens
        
        Args:
            run_id: ID of the run to update """
        
        session = self.get_session()
        try:
            # Get the run 
            run = session.query(EvalRun).filter_by(id=run_id).first()
            if not run:
                return
            
            # Get all results for this run
            results = run.results
            if not results:
                return
            
             
            # Calculate averages with type safety
            run.total_queries = len(results)
            run.avg_faithfulness = sum(float(r.faithfulness_score or 0) for r in results) / len(results)
            run.avg_relevance = sum(float(r.relevance_score or 0) for r in results) / len(results)
            run.avg_completeness = sum(float(r.completeness_score or 0) for r in results) / len(results)

            # Hallucination rate (percentage of answers with hallucinations)
            hallucinations = sum(int(r.hallucination_detected or 0) for r in results)
            run.hallucination_rate = (hallucinations / len(results)) * 100

            # Performance metrics
            run.avg_latency = sum(float(r.latency or 0) for r in results) / len(results)
            run.total_tokens = sum(int(r.tokens_used or 0) for r in results)

            session.commit()
        finally:
            session.close()

    def get_all_runs(self):
        """ get all evaluation runs, ordered by most recent first.
        
        Returns:
            List of EvalRun objects"""
        
        session = self.get_session()
        try:
            return session.query(EvalRun).order_by(EvalRun.created_at.desc()).all()
        finally:
            session.close()

    def get_run_by_id(self, run_id):
        """
        Get a specific run by ID.
        
        Args:
            run_id: ID of the run
            
        Returns:
            EvalRun object or None if not found
        """
        session = self.get_session()
        try:
            return session.query(EvalRun).filter_by(id=run_id).first()
        finally:
            session.close()

    def get_results_by_run(self, run_id):
        """
        Get all results for a specific run.
        
        Args:
            run_id: ID of the run
            
        Returns:
            List of EvalResult objects
        """
        session = self.get_session()
        try:
            return session.query(EvalResult).filter_by(run_id=run_id).all()
        finally:
            session.close()

db = Database()