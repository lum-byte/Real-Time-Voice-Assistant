# Real-Time Local Voice AI Assistant

A fully local voice-to-voice AI assistant built with FastAPI, Whisper STT, Ollama LLMs, and neural TTS, orchestrated using LangGraph.

## Overview
This project demonstrates a modular real-time AI voice pipeline capable of:

- Speech-to-text transcription
- Local LLM reasoning
- Text-to-speech synthesis
- Voice-to-voice conversational interaction
- API-based deployment via FastAPI

All components run locally without external APIs.

## Architecture

Mic/Input  
↓  
FastAPI Endpoint  
↓  
Whisper (Speech-to-Text)  
↓  
Ollama LLM (Reasoning)  
↓  
LangGraph Orchestration  
↓  
Neural TTS (Kokoro)  
↓  
Audio Response  

## Features

- Fully local AI pipeline (no cloud dependency)
- Modular architecture for model swapping
- FastAPI service deployment
- Interruptible voice responses
- Configurable STT, LLM, and TTS components

## Tech Stack

- Python
- FastAPI
- Whisper / Faster-Whisper
- Ollama (Local LLM)
- LangGraph
- Kokoro TTS
- Docker-ready structure

## Running the API

Start server:
```bash
uvicorn app.main:app --reload
