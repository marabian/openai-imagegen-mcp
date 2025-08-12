# Add lifespan support for startup/shutdown with strong typing
import os
import json
import base64
import time
from contextlib import asynccontextmanager
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Optional, Dict, List, Tuple, Any, Literal
import datetime

# Import OpenAI and Pydantic Settings
import openai
from pydantic_settings import BaseSettings
from pydantic import Field

from mcp.server.fastmcp import Context, FastMCP, Image as MCPImage

# Configuration settings loaded from environment variables
class Settings(BaseSettings):
    # Defines application settings, loading values from environment variables.
    openai_api_key: str = Field(..., alias='OPENAI_API_KEY')
    default_save_dir: str = Field(default='./generated-images', alias='DEFAULT_SAVE_DIR')

    class Config:
        # Allows loading from a .env file if present
        env_file = '.env'
        extra = 'ignore'  # Ignore extra fields from env

# Application context holding shared resources like the OpenAI client
@dataclass
class AppContext:
    # Holds shared application state, accessible within tools.
    client: openai.Client
    settings: Settings  # Keep settings accessible if needed
    current_save_dir: str  # Keep track of the current save directory

# Manages the application lifecycle, initializing and cleaning up resources
@asynccontextmanager
async def app_lifespan(server: FastMCP) -> AsyncIterator[AppContext]:
    """
    Manage application lifecycle: initialize OpenAI client on startup.

    Args:
        server (FastMCP): The FastMCP server instance.

    Yields:
        AppContext: The application context containing the initialized OpenAI client.
    """
    # Load settings from environment variables
    settings = Settings()

    # Configure OpenAI client
    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY environment variable not set.")

    # Create OpenAI client
    client = openai.Client(api_key=settings.openai_api_key)

    # Normalize and expand the default save directory
    default_save_dir = os.path.expanduser(settings.default_save_dir)
    
    # Ensure save directory exists
    os.makedirs(default_save_dir, exist_ok=True)
    print(f"Default save directory set to: {default_save_dir}")
    
    try:
        # Provide the context to the application
        yield AppContext(
            client=client, 
            settings=settings, 
            current_save_dir=default_save_dir
        )
    finally:
        # Cleanup on shutdown (if necessary)
        print("Shutting down OpenAI Image Generation MCP server.")

# Initialize the MCP Server with the lifespan manager
mcp = FastMCP("OpenAI Image Generation MCP Server", lifespan=app_lifespan)

# Tool to generate an image
@mcp.tool()
async def generate_image(
    ctx: Context,
    prompt: str,
    model: str = "gpt-image-1",
    size: str = "1024x1024",
    quality: str = "auto",
    output_format: str = "png",
    background: str = "auto",
    n: int = 1,
    save_dir: Optional[str] = None,
    filename: Optional[str] = None
) -> Dict[str, Any]:
    """
    Generate an image using OpenAI's image generation API.

    Args:
        ctx (Context): The MCP context.
        prompt (str): The prompt to generate an image from.
        model (str): The model to use. Defaults to "gpt-image-1".
        size (str): The size of the generated image. For gpt-image-1, options include: "1024x1024", "1536x1024", "1024x1536", or "auto". Defaults to "1024x1024".
        quality (str): The quality of the generated image. For gpt-image-1, options include: "high", "medium", "low", or "auto". Defaults to "auto".
        output_format (str): The format of the generated image. For gpt-image-1, options include: "png", "jpeg", or "webp". Defaults to "png".
        background (str): The background transparency setting. For gpt-image-1, options include: "transparent", "opaque", or "auto". Defaults to "auto".
        n (int): The number of images to generate. Defaults to 1.
        save_dir (Optional[str]): Directory to save the generated images. Defaults to None (uses current save directory). Make sure to pass the string in double quotes.
        filename (Optional[str]): Desired filename for the output image. If not provided, a timestamp-based name will be used. If generating multiple images (n > 1), an index will be appended (e.g., filename_1.png, filename_2.png). Extension is determined by output_format. Make sure to pass the string in double quotes.

    Returns:
        Dict[str, Any]: A dictionary containing the API response and the paths to the saved images.
    """
    # Access the OpenAI client from the lifespan context
    client = ctx.request_context.lifespan_context.client
    app_context = ctx.request_context.lifespan_context
    
    # Determine save directory
    if save_dir:
        # Normalize and expand the path
        expanded_dir = os.path.expanduser(save_dir)
        # Convert to absolute path if it's not already
        if not os.path.isabs(expanded_dir):
            expanded_dir = os.path.abspath(expanded_dir)
        save_directory = expanded_dir
    else:
        save_directory = app_context.current_save_dir
    
    os.makedirs(save_directory, exist_ok=True)
    print(f"Saving generated images to: {save_directory}")
    
    # Determine output prefix
    base_filename = filename if filename else f"img_{int(time.time())}"
    
    # Validate parameters
    if model != "gpt-image-1":
        return {"error": "Only gpt-image-1 model is supported"}
    
    if size not in ["1024x1024", "1536x1024", "1024x1536", "auto"]:
        return {"error": f"Invalid size: {size}. For gpt-image-1, must be one of '1024x1024', '1536x1024' (landscape), '1024x1536' (portrait), or 'auto'"}
    
    if quality not in ["high", "medium", "low", "auto"]:
        return {"error": f"Invalid quality: {quality}. For gpt-image-1, must be one of 'high', 'medium', 'low', or 'auto'"}
    
    if output_format not in ["png", "jpeg", "webp"]:
        return {"error": f"Invalid output_format: {output_format}. For gpt-image-1, must be one of 'png', 'jpeg', or 'webp'"}
    
    if background not in ["transparent", "opaque", "auto"]:
        return {"error": f"Invalid background: {background}. For gpt-image-1, must be one of 'transparent', 'opaque', or 'auto'"}
    
    if background == "transparent" and output_format not in ["png", "webp"]:
        return {"error": "Transparent background requires png or webp output format"}

    try:
        response = client.images.generate(
            model=model,
            prompt=prompt,
            n=n,
            size=size,
            quality=quality,
            background=background,
            output_format=output_format
        )
        
        # Save images
        saved_paths = []
        
        for i, image_data in enumerate(response.data):
            # Base64 data is provided directly from gpt-image-1
            if hasattr(image_data, 'b64_json'):
                image_binary = base64.b64decode(image_data.b64_json)
                
                # Construct filename
                if n > 1:
                    current_filename = f"{base_filename}_{i+1}.{output_format}"
                else:
                    # Remove extension from provided filename if it exists, then add correct one
                    name_part = os.path.splitext(base_filename)[0] if filename else base_filename
                    current_filename = f"{name_part}.{output_format}"

                file_path = os.path.join(save_directory, current_filename)
                
                with open(file_path, "wb") as f:
                    f.write(image_binary)
                
                saved_paths.append(file_path)
        
        # Format response
        usage_data = None
        _usage_obj = getattr(response, 'usage', None)
        if _usage_obj is not None:
            if hasattr(_usage_obj, 'model_dump'):
                usage_data = _usage_obj.model_dump()
            else:
                usage_data = str(_usage_obj)

        result = {
            "success": True,
            "prompt": prompt,
            "model": model,
            "total_images": len(saved_paths),
            "saved_paths": saved_paths,
            "response_metadata": {
                "created": response.created,
                "usage": usage_data
            }
        }
        
        return result
        
    except Exception as e:
        print(f"Error generating image: {e}")
        return {"error": f"Error generating image: {e}"}

# Tool to edit an image
@mcp.tool()
async def edit_image(
    ctx: Context,
    prompt: str,
    image_paths: List[str],
    model: str = "gpt-image-1",
    quality: str = "auto",
    output_format: str = "png",
    background: str = "auto",
    n: int = 1,
    save_dir: Optional[str] = None,
    filename: Optional[str] = None
) -> Dict[str, Any]:
    """
    Edit one or more images using OpenAI's image edit API.

    Args:
        ctx (Context): The MCP context.
        prompt (str): The prompt describing the desired edits.
        image_paths (List[str]): Paths to the image files to edit (up to 16 for gpt-image-1).
        model (str): The model to use. Defaults to "gpt-image-1".
        quality (str): The quality of the generated image. For gpt-image-1, options include: "high", "medium", "low", or "auto". Defaults to "auto".
        output_format (str): The format of the generated image. For gpt-image-1, options include: "png", "jpeg", or "webp". Defaults to "png".
        background (str): The background transparency setting. For gpt-image-1, options include: "transparent", "opaque", or "auto". Defaults to "auto".
        n (int): The number of images to generate. Defaults to 1.
        save_dir (Optional[str]): Directory to save the edited images. Defaults to None (uses current save directory).
        filename (Optional[str]): Desired filename for the output image. If not provided, a timestamp-based name will be used. If generating multiple images (n > 1), an index will be appended (e.g., filename_1.png, filename_2.png). Extension is determined by output_format.

    Returns:
        Dict[str, Any]: A dictionary containing the API response and the paths to the saved edited images.
    """
    # Access the OpenAI client from the lifespan context
    client = ctx.request_context.lifespan_context.client
    app_context = ctx.request_context.lifespan_context
    
    # Determine save directory
    if save_dir:
        # Normalize and expand the path
        expanded_dir = os.path.expanduser(save_dir)
        # Convert to absolute path if it's not already
        if not os.path.isabs(expanded_dir):
            expanded_dir = os.path.abspath(expanded_dir)
        save_directory = expanded_dir
    else:
        save_directory = app_context.current_save_dir
    
    os.makedirs(save_directory, exist_ok=True)
    print(f"Saving generated images to: {save_directory}")
    
    # Determine output prefix
    base_filename = filename if filename else f"edit_{int(time.time())}"
    
    # Validate parameters
    if model != "gpt-image-1":
        return {"error": "Only gpt-image-1 model is supported"}
    
    if not image_paths:
        return {"error": "The 'image_paths' list cannot be empty. Please provide at least one image path for editing."}
    
    image_to_edit_path = image_paths[0] # Process the first image

    if len(image_paths) > 1:
        print(f"Warning: {len(image_paths)} image paths were provided to edit_image. The OpenAI edit API processes one image at a time. Only the first image ('{image_to_edit_path}') will be processed. Subsequent paths will be ignored.")
        # Consider future enhancements: either loop through paths or restrict the tool to accept only a single image_path string.

    if quality not in ["high", "medium", "low", "auto"]:
        return {"error": f"Invalid quality: {quality}. For gpt-image-1, must be one of 'high', 'medium', 'low', or 'auto'"}
    
    if output_format not in ["png", "jpeg", "webp"]:
        return {"error": f"Invalid output_format: {output_format}. For gpt-image-1, must be one of 'png', 'jpeg', or 'webp'"}
    
    if background not in ["transparent", "opaque", "auto"]:
        return {"error": f"Invalid background: {background}. For gpt-image-1, must be one of 'transparent', 'opaque', or 'auto'"}
    
    if background == "transparent" and output_format not in ["png", "webp"]:
        return {"error": "Transparent background requires png or webp output format"}

    # Check if the selected image for editing exists
    if not os.path.exists(image_to_edit_path):
        return {"error": f"The image specified for editing does not exist: {image_to_edit_path}"}

    # OpenAI API requires the input image for edits to be a PNG file, square, and less than 4MB.
    # Adding these checks would make the tool more robust. For example:
    # if not image_to_edit_path.lower().endswith(".png"):
    #     return {"error": "Input image for editing must be a PNG file."}
    # if os.path.getsize(image_to_edit_path) > 4 * 1024 * 1024: # 4MB
    #     return {"error": "Input image for editing must be less than 4MB."}

    try:
        # Prepare the single image for the API by opening it in binary read mode
        with open(image_to_edit_path, "rb") as image_file_object:
            # Call the OpenAI API for image editing, passing the file object
            response = client.images.edit(
                model=model,
                prompt=prompt,
                image=image_file_object,  # Pass the file-like object
                n=n,
                quality=quality,
                background=background,
            )
        
        # Save edited images
        saved_paths = []
        
        for i, image_data in enumerate(response.data):
            # Base64 data is provided directly from gpt-image-1
            if hasattr(image_data, 'b64_json'):
                image_binary = base64.b64decode(image_data.b64_json)
                
                # Construct filename
                if n > 1:
                    current_filename = f"{base_filename}_{i+1}.{output_format}"
                else:
                    # Remove extension from provided filename if it exists, then add correct one
                    name_part = os.path.splitext(base_filename)[0] if filename else base_filename
                    current_filename = f"{name_part}.{output_format}"

                file_path = os.path.join(save_directory, current_filename)
                
                with open(file_path, "wb") as f:
                    f.write(image_binary)
                
                saved_paths.append(file_path)
        
        # Format response
        usage_data = None
        _usage_obj = getattr(response, 'usage', None)
        if _usage_obj is not None:
            if hasattr(_usage_obj, 'model_dump'):
                usage_data = _usage_obj.model_dump()
            else:
                usage_data = str(_usage_obj)

        result = {
            "success": True,
            "prompt": prompt,
            "model": model,
            "total_images": len(saved_paths),
            "saved_paths": saved_paths,
            "response_metadata": {
                "created": response.created,
                "usage": usage_data
            }
        }
        
        return result
        
    except Exception as e:
        print(f"Error editing image: {e}")
        return {"error": f"Error editing image: {e}"}

# Tool to get available models
@mcp.tool()
async def get_available_models(ctx: Context) -> Dict[str, Any]:
    """
    Get information about available OpenAI image generation models.

    Args:
        ctx (Context): The MCP context.

    Returns:
        Dict[str, Any]: Information about available models.
    """
    # For now, we only support gpt-image-1
    models = [
        {
            "id": "gpt-image-1",
            "features": {
                "sizes": ["1024x1024", "1536x1024", "1024x1536", "auto"],
                "qualities": ["high", "medium", "low", "auto"],
                "output_formats": ["png", "jpeg", "webp"],
                "backgrounds": ["transparent", "opaque", "auto"],
                "max_input_images_for_edit": 16
            }
        }
    ]
    
    return {
        "success": True,
        "models": models
    }

# Tool to set the save directory
@mcp.tool()
async def set_save_directory(ctx: Context, directory: str) -> Dict[str, Any]:
    """
    Set the directory where generated images will be saved.

    Args:
        ctx (Context): The MCP context.
        directory (str): The directory path. Can be absolute or relative.
                        Supports ~ for home directory expansion.

    Returns:
        Dict[str, Any]: A status message.
    """
    try:
        app_context = ctx.request_context.lifespan_context
        
        # Normalize and expand the path (handle ~ for home directory)
        expanded_dir = os.path.expanduser(directory)
        
        # Convert to absolute path if it's not already
        if not os.path.isabs(expanded_dir):
            # If it's a relative path, it will be relative to current working directory
            expanded_dir = os.path.abspath(expanded_dir)
        
        # Create the directory if it doesn't exist
        os.makedirs(expanded_dir, exist_ok=True)
        
        # Update the current save directory
        app_context.current_save_dir = expanded_dir
        
        return {
            "success": True,
            "message": f"Save directory set to: {expanded_dir}",
            "directory": expanded_dir
        }
    except Exception as e:
        print(f"Error setting save directory: {e}")
        return {"error": f"Error setting save directory: {e}"}

# Tool to list saved images
@mcp.tool()
async def list_saved_images(
    ctx: Context,
    directory: Optional[str] = None,
    include_info: bool = False
) -> Dict[str, Any]:
    """
    List all images in the specified directory.

    Args:
        ctx (Context): The MCP context.
        directory (Optional[str]): The directory to list images from. Defaults to None (uses current save directory).
        include_info (bool): Whether to include file information like size and creation date. Defaults to False.

    Returns:
        Dict[str, Any]: A list of images and their information.
    """
    try:
        app_context = ctx.request_context.lifespan_context
        
        # Determine directory to list
        if directory:
            # Normalize and expand the path
            expanded_dir = os.path.expanduser(directory)
            # Convert to absolute path if it's not already
            if not os.path.isabs(expanded_dir):
                expanded_dir = os.path.abspath(expanded_dir)
            target_dir = expanded_dir
        else:
            target_dir = app_context.current_save_dir
        
        if not os.path.exists(target_dir):
            return {"error": f"Directory does not exist: {target_dir}"}
        
        # Get list of image files
        image_extensions = ['.png', '.jpg', '.jpeg', '.webp']
        images = []
        
        for filename in os.listdir(target_dir):
            file_path = os.path.join(target_dir, filename)
            if os.path.isfile(file_path) and any(filename.lower().endswith(ext) for ext in image_extensions):
                if include_info:
                    # Get file stats
                    stats = os.stat(file_path)
                    images.append({
                        "filename": filename,
                        "path": file_path,
                        "size_bytes": stats.st_size,
                        "created": datetime.datetime.fromtimestamp(stats.st_ctime).isoformat(),
                        "modified": datetime.datetime.fromtimestamp(stats.st_mtime).isoformat()
                    })
                else:
                    images.append(file_path)
        
        return {
            "success": True,
            "directory": target_dir,
            "image_count": len(images),
            "images": images
        }
    except Exception as e:
        print(f"Error listing saved images: {e}")
        return {"error": f"Error listing saved images: {e}"}

# Run the server if the script is executed directly
if __name__ == "__main__":
    mcp.run()
