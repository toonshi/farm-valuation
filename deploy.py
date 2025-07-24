"""
Deployment Script for Kenya Land Valuation & Crop Yield Prediction System

This script provides utilities to deploy the application to various cloud providers.
"""

import os
import sys
import subprocess
import shutil
from pathlib import Path
import json
import webbrowser
from typing import Optional, Dict, Any

# Project directories
PROJECT_ROOT = Path(__file__).parent.absolute()
MODEL_DIR = PROJECT_ROOT / 'models' / 'best'
DATA_DIR = PROJECT_ROOT / 'data'
FEEDBACK_DIR = DATA_DIR / 'feedback'

# Deployment configurations
DEPLOYMENT_CONFIG = {
    'heroku': {
        'requirements': 'requirements.txt',
        'procfile': 'Procfile',
        'runtime': 'python-3.9.13',
        'web_dyno': 'web: gunicorn run:app',
        'worker_dyno': 'worker: python src/worker.py',
        'addons': ['heroku-postgresql:hobby-dev']
    },
    'aws': {
        'requirements': 'requirements.txt',
        'runtime': 'python3.9',
        'instance_type': 't3.medium',
        'region': 'eu-west-2',  # London
        'ports': [5000, 80, 443]
    }
}

class DeploymentError(Exception):
    """Custom exception for deployment-related errors."""
    pass

class DeploymentManager:
    """Manages the deployment of the application to various cloud providers."""
    
    def __init__(self, provider: str = 'heroku', app_name: Optional[str] = None):
        """Initialize the deployment manager.
        
        Args:
            provider: The cloud provider to deploy to ('heroku' or 'aws')
            app_name: Optional name for the deployed application
        """
        self.provider = provider.lower()
        self.app_name = app_name
        self.config = DEPLOYMENT_CONFIG.get(self.provider)
        
        if not self.config:
            raise ValueError(f"Unsupported provider: {provider}")
    
    def check_prerequisites(self) -> bool:
        """Check if all prerequisites for deployment are met."""
        print("\n🔍 Checking deployment prerequisites...")
        
        # Check if models exist
        if not (MODEL_DIR / 'land_value_model.pkl').exists():
            raise DeploymentError("Land value model not found. Please train the model first.")
        
        if not (MODEL_DIR / 'yield_model.pkl').exists():
            raise DeploymentError("Crop yield model not found. Please train the model first.")
        
        # Check for required files
        required_files = [
            'requirements.txt',
            'Procfile',
            'run.py',
            'api/__init__.py',
            'api/feedback.py',
            'api/templates/index.html'
        ]
        
        for file in required_files:
            if not (PROJECT_ROOT / file).exists():
                raise DeploymentError(f"Required file not found: {file}")
        
        print("✅ All prerequisites met!")
        return True
    
    def setup_environment(self) -> None:
        """Set up the deployment environment."""
        print("\n⚙️ Setting up deployment environment...")
        
        # Create necessary directories
        FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
        
        # Create .env file if it doesn't exist
        env_file = PROJECT_ROOT / '.env'
        if not env_file.exists():
            with open(env_file, 'w') as f:
                f.write("# Application Configuration\n")
                f.write("FLASK_APP=run.py\n")
                f.write("FLASK_ENV=production\n")
                f.write("SECRET_KEY=your-secret-key-here\n\n")
                f.write("# Database Configuration\n")
                f.write("DATABASE_URL=sqlite:///data/landvalue.db\n\n")
                f.write("# API Keys\n")
                f.write("GOOGLE_MAPS_API_KEY=your-google-maps-api-key\n")
                f.write("OPENWEATHER_API_KEY=your-openweather-api-key\n")
            
            print("ℹ️  Created .env file. Please update it with your configuration.")
        
        print("✅ Environment setup complete!")
    
    def deploy_to_heroku(self) -> None:
        """Deploy the application to Heroku."""
        print("\n🚀 Deploying to Heroku...")
        
        try:
            # Check if Heroku CLI is installed
            try:
                subprocess.run(['heroku', '--version'], 
                             check=True, 
                             stdout=subprocess.PIPE, 
                             stderr=subprocess.PIPE)
            except (subprocess.CalledProcessError, FileNotFoundError):
                raise DeploymentError(
                    "Heroku CLI is not installed. "
                    "Please install it from https://devcenter.heroku.com/articles/heroku-cli"
                )
            
            # Login to Heroku if not already logged in
            print("🔑 Checking Heroku login status...")
            login_check = subprocess.run(
                ['heroku', 'auth:whoami'],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )
            
            if login_check.returncode != 0:
                print("Please log in to your Heroku account...")
                subprocess.run(['heroku', 'login'], check=True)
            
            # Create a new Heroku app if no name is provided
            if not self.app_name:
                import random
                import string
                random_suffix = ''.join(random.choices(string.ascii_lowercase + string.digits, k=6))
                self.app_name = f"kenya-land-{random_suffix}"
                print(f"No app name provided. Generated name: {self.app_name}")
            
            # Create or update the Heroku app
            print(f"📦 Creating/updating Heroku app: {self.app_name}")
            subprocess.run(
                ['heroku', 'apps:info', '--app', self.app_name],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )
            
            if not os.path.exists(os.path.join(PROJECT_ROOT, '.git')):
                subprocess.run(['git', 'init'], cwd=PROJECT_ROOT, check=True)
            
            # Set up the Heroku remote
            subprocess.run(
                ['git', 'remote', 'remove', 'heroku'],
                cwd=PROJECT_ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )
            
            subprocess.run(
                ['heroku', 'git:remote', '-a', self.app_name],
                cwd=PROJECT_ROOT,
                check=True
            )
            
            # Create a runtime.txt file
            with open(PROJECT_ROOT / 'runtime.txt', 'w') as f:
                f.write(f"python-{self.config['runtime']}")
            
            # Create a Procfile if it doesn't exist
            if not (PROJECT_ROOT / 'Procfile').exists():
                with open(PROJECT_ROOT / 'Procfile', 'w') as f:
                    f.write(f"{self.config['web_dyno']}\n")
                    f.write(f"{self.config['worker_dyno']}")
            
            # Add all files to git
            subprocess.run(['git', 'add', '.'], cwd=PROJECT_ROOT, check=True)
            
            # Commit changes
            commit_message = f"Deploy {self.app_name} to Heroku"
            subprocess.run(
                ['git', 'commit', '-m', commit_message],
                cwd=PROJECT_ROOT,
                check=True
            )
            
            # Deploy to Heroku
            print("🚀 Deploying application to Heroku...")
            subprocess.run(
                ['git', 'push', 'heroku', 'main', '--force'],
                cwd=PROJECT_ROOT,
                check=True
            )
            
            # Set up environment variables
            print("🔧 Configuring environment variables...")
            env_vars = {
                'FLASK_APP': 'run.py',
                'FLASK_ENV': 'production',
                'PYTHONUNBUFFERED': 'true',
                'WEB_CONCURRENCY': '3'
            }
            
            for key, value in env_vars.items():
                subprocess.run(
                    ['heroku', 'config:set', f"{key}={value}"],
                    cwd=PROJECT_ROOT,
                    check=True
                )
            
            # Add required add-ons
            for addon in self.config['addons']:
                print(f"➕ Adding {addon}...")
                subprocess.run(
                    ['heroku', 'addons:create', addon],
                    cwd=PROJECT_ROOT,
                    check=True
                )
            
            # Run database migrations (if any)
            print("🔄 Running database migrations...")
            subprocess.run(
                ['heroku', 'run', 'python', 'scripts/migrate.py'],
                cwd=PROJECT_ROOT,
                check=True
            )
            
            # Open the deployed application
            app_url = f"https://{self.app_name}.herokuapp.com"
            print(f"\n🎉 Deployment successful! Opening {app_url} in your browser...")
            webbrowser.open(app_url)
            
        except subprocess.CalledProcessError as e:
            print(f"❌ Error during deployment: {e}")
            print(f"Command output: {e.output.decode() if e.output else 'No output'}")
            raise DeploymentError(f"Failed to deploy to Heroku: {e}")
    
    def deploy_to_aws(self) -> None:
        """Deploy the application to AWS (simplified version)."""
        print("\n🚀 Deploying to AWS...")
        print("This is a simplified version of AWS deployment. "
              "For a complete setup, consider using AWS Elastic Beanstalk or ECS.")
        
        # This is a placeholder for AWS deployment logic
        # In a real-world scenario, you would:
        # 1. Set up an EC2 instance or ECS cluster
        # 2. Configure security groups and IAM roles
        # 3. Deploy the application using Docker or directly
        # 4. Set up a load balancer and auto-scaling
        
        print("\nFor AWS deployment, please follow these steps:")
        print("1. Create an EC2 instance with Ubuntu/Debian")
        print("2. Install Docker and Docker Compose")
        print("3. Clone this repository")
        print("4. Run 'docker-compose up -d'")
        print("5. Set up a reverse proxy with Nginx")
        print("\nOr use AWS Elastic Beanstalk with the included Dockerrun.aws.json")
        
        # Create a sample Dockerfile if it doesn't exist
        dockerfile_path = PROJECT_ROOT / 'Dockerfile'
        if not dockerfile_path.exists():
            with open(dockerfile_path, 'w') as f:
                f.write("""# Use an official Python runtime as a parent image
FROM python:3.9-slim

# Set the working directory in the container
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy the current directory contents into the container
COPY . .

# Install any needed packages specified in requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Make port 5000 available to the world outside this container
EXPOSE 5000

# Define environment variable
ENV FLASK_APP=run.py
ENV FLASK_ENV=production

# Run the application
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "run:app"]
""")
            print("\n📦 Created Dockerfile for containerized deployment")
        
        # Create a sample docker-compose.yml if it doesn't exist
        compose_path = PROJECT_ROOT / 'docker-compose.yml'
        if not compose_path.exists():
            with open(compose_path, 'w') as f:
                f.write("""version: '3.8'

services:
  web:
    build: .
    ports:
      - "5000:5000"
    volumes:
      - .:/app
    environment:
      - FLASK_APP=run.py
      - FLASK_ENV=production
    restart: always
""")
            print("📦 Created docker-compose.yml for local development")
        
        print("\nFor AWS deployment, you can use the provided Dockerfile "
              "with ECS or Elastic Beanstalk.")
    
    def deploy(self) -> None:
        """Deploy the application to the selected provider."""
        try:
            self.check_prerequisites()
            self.setup_environment()
            
            if self.provider == 'heroku':
                self.deploy_to_heroku()
            elif self.provider == 'aws':
                self.deploy_to_aws()
            else:
                raise ValueError(f"Unsupported provider: {self.provider}")
            
            print("\n✅ Deployment completed successfully!")
            
        except Exception as e:
            print(f"\n❌ Deployment failed: {e}")
            sys.exit(1)

def main():
    """Main entry point for the deployment script."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Deploy the Kenya Land Valuation & Crop Yield Prediction System.'
    )
    
    parser.add_argument(
        '--provider',
        type=str,
        choices=['heroku', 'aws'],
        default='heroku',
        help='Cloud provider to deploy to (default: heroku)'
    )
    
    parser.add_argument(
        '--app-name',
        type=str,
        help='Name of the application (required for Heroku)'
    )
    
    args = parser.parse_args()
    
    try:
        deployer = DeploymentManager(provider=args.provider, app_name=args.app_name)
        deployer.deploy()
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()
