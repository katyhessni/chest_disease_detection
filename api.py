from fastapi import FastAPI
import fastapi
import numpy as np
import cv2
from fastapi.responses import FileResponse
import uvicorn
from pydantic import BaseModel
import base64
from Main import main
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()


class Myfile(BaseModel):
    base64:str 
@app.post("/" )
async def read_ret_image(data:Myfile):
        
    decodedData = base64.b64decode((data.base64))
    cl_name =  main(image = decodedData)
    return (cl_name)

uvicorn.run(app, host="0.0.0.0", port=8000)