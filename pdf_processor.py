"""
PDF Processor for extracting text from PDF documents
"""
import fitz  # PyMuPDF
from pathlib import Path
from typing import List, Dict, Any, Optional, BinaryIO
import re
import hashlib
import shutil
import config


class PDFProcessor:
    """
    Extract text and metadata from PDF documents
    """
    
    def __init__(self):
        self.upload_dir = config.PDF_DIR
    
    def _clean_text(self, text: str) -> str:
        """Clean extracted text"""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove special characters but keep punctuation
        text = re.sub(r'[^\w\s.,!?;:\-\'\"()]+', ' ', text)
        return text.strip()
    
    def extract_from_path(self, pdf_path: str) -> Dict[str, Any]:
        """
        Extract text from a PDF file path
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Dict with extracted text and metadata
        """
        pdf_path = Path(pdf_path)
        
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        
        return self._extract_pdf(pdf_path)
    
    def extract_from_bytes(self, pdf_bytes: bytes, filename: str = "uploaded.pdf") -> Dict[str, Any]:
        """
        Extract text from PDF bytes
        
        Args:
            pdf_bytes: PDF file content as bytes
            filename: Original filename
            
        Returns:
            Dict with extracted text and metadata
        """
        # Save to temp location
        file_hash = hashlib.md5(pdf_bytes).hexdigest()[:8]
        safe_name = re.sub(r'[^\w\-_.]', '_', filename)
        save_path = self.upload_dir / f"{file_hash}_{safe_name}"
        
        with open(save_path, 'wb') as f:
            f.write(pdf_bytes)
        
        return self._extract_pdf(save_path)
    
    def extract_from_file(self, file_obj: BinaryIO, filename: str = "uploaded.pdf") -> Dict[str, Any]:
        """
        Extract text from a file object
        
        Args:
            file_obj: File object (like from Gradio)
            filename: Original filename
            
        Returns:
            Dict with extracted text and metadata
        """
        pdf_bytes = file_obj.read()
        return self.extract_from_bytes(pdf_bytes, filename)
    
    def _extract_pdf(self, pdf_path: Path) -> Dict[str, Any]:
        """
        Core PDF extraction logic
        """
        try:
            doc = fitz.open(str(pdf_path))
            
            # Extract metadata
            metadata = doc.metadata or {}
            
            # Extract text from all pages
            pages = []
            full_text = []
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                text = page.get_text("text")
                cleaned_text = self._clean_text(text)
                
                if cleaned_text:
                    pages.append({
                        "page_number": page_num + 1,
                        "text": cleaned_text,
                        "char_count": len(cleaned_text)
                    })
                    full_text.append(cleaned_text)
            
            doc.close()
            
            return {
                "filename": pdf_path.name,
                "filepath": str(pdf_path),
                "title": metadata.get("title", pdf_path.stem),
                "author": metadata.get("author", "Unknown"),
                "subject": metadata.get("subject", ""),
                "page_count": len(pages),
                "total_chars": sum(p["char_count"] for p in pages),
                "pages": pages,
                "full_text": "\n\n".join(full_text),
                "metadata": metadata
            }
            
        except Exception as e:
            raise ValueError(f"Error processing PDF: {e}")
    
    def process_uploaded_file(self, file_path: str) -> Dict[str, Any]:
        """
        Process an uploaded file (from Gradio filepath)
        
        Args:
            file_path: Path to uploaded file
            
        Returns:
            Dict with extracted text and metadata
        """
        source_path = Path(file_path)
        
        if not source_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # Copy to our upload directory
        file_hash = hashlib.md5(source_path.read_bytes()).hexdigest()[:8]
        dest_path = self.upload_dir / f"{file_hash}_{source_path.name}"
        
        if not dest_path.exists():
            shutil.copy2(source_path, dest_path)
        
        return self._extract_pdf(dest_path)


# Singleton instance
pdf_processor = PDFProcessor()
