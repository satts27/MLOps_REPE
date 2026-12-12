pipeline {
    agent any

    options {
        timestamps()
        timeout(time: 60, unit: 'MINUTES')
        disableConcurrentBuilds()
    }

    environment {
        BACKEND_IMAGE  = 'mlops-repe-backend'
        FRONTEND_IMAGE = 'mlops-repe-frontend'
        COLLECTOR_IMAGE = 'mlops-repe-collector'
        EMAIL_RECIPIENT = 'Abutalha.Maniyar@iiitb.ac.in'
    }

    stages {

        stage('Checkout') {
            steps {
                checkout scm
                echo 'Source code checked out successfully.'
            }
        }

        stage('Check Environment') {
            steps {
                sh '''
                    set -e
                    python3 --version
                    node --version
                    npm --version
                    docker --version
                    docker compose version
                '''
            }
        }

        stage('Python Syntax Check') {
            steps {
                sh '''
                    python3 -m compileall -q backend ingestion experiments
                '''
            }
        }

        stage('Frontend Validation') {
            steps {
                dir('frontend') {
                    sh '''
                        npm ci
                        npm run lint
                        npm run build
                    '''
                }
            }
        }

        stage('Docker Compose Validation') {
            steps {
                sh '''
                    set -e

                    # Create a placeholder environment file for CI
                    # if one does not already exist.
                    if [ ! -f .env ]; then
                        cp .env.example .env
                    fi

                    docker compose config -q
                '''
            }
        }

        stage('Build Docker Images') {
            steps {
                sh '''
                    set -e

                    docker build \
                        -f Dockerfile.backend \
                        -t mlops-repe-backend:${BUILD_NUMBER} .

                    docker build \
                        -f frontend/Dockerfile \
                        -t mlops-repe-frontend:${BUILD_NUMBER} \
                        frontend

                    docker build \
                        -f Dockerfile.collector \
                        -t mlops-repe-collector:${BUILD_NUMBER} .
                '''
            }
        }

        stage('Publish Docker Images') {
            when {
                expression {
                    env.BRANCH_NAME == 'main' ||
                    env.GIT_BRANCH == 'origin/main'
                }
            }

            environment {
                DOCKERHUB = credentials('dockerhub-creds')
            }

            steps {
                sh '''
                    set -e

                    echo "$DOCKERHUB_PSW" | docker login \
                        -u "$DOCKERHUB_USR" \
                        --password-stdin

                    docker tag mlops-repe-backend:${BUILD_NUMBER} \
                        $DOCKERHUB_USR/$BACKEND_IMAGE:latest

                    docker tag mlops-repe-frontend:${BUILD_NUMBER} \
                        $DOCKERHUB_USR/$FRONTEND_IMAGE:latest

                    docker tag mlops-repe-collector:${BUILD_NUMBER} \
                        $DOCKERHUB_USR/$COLLECTOR_IMAGE:latest

                    docker tag mlops-repe-backend:${BUILD_NUMBER} \
                        $DOCKERHUB_USR/$BACKEND_IMAGE:sha-${GIT_COMMIT}

                    docker tag mlops-repe-frontend:${BUILD_NUMBER} \
                        $DOCKERHUB_USR/$FRONTEND_IMAGE:sha-${GIT_COMMIT}

                    docker tag mlops-repe-collector:${BUILD_NUMBER} \
                        $DOCKERHUB_USR/$COLLECTOR_IMAGE:sha-${GIT_COMMIT}

                    docker push $DOCKERHUB_USR/$BACKEND_IMAGE:latest
                    docker push $DOCKERHUB_USR/$FRONTEND_IMAGE:latest
                    docker push $DOCKERHUB_USR/$COLLECTOR_IMAGE:latest

                    docker push $DOCKERHUB_USR/$BACKEND_IMAGE:sha-${GIT_COMMIT}
                    docker push $DOCKERHUB_USR/$FRONTEND_IMAGE:sha-${GIT_COMMIT}
                    docker push $DOCKERHUB_USR/$COLLECTOR_IMAGE:sha-${GIT_COMMIT}

                    docker logout
                '''
            }
        }
    }

   post {
    success {
        echo 'MLOps_REPE Jenkins pipeline completed successfully!'

        emailext(
            subject: "SUCCESS: ${JOB_NAME} - Build #${BUILD_NUMBER}",
            body: """
Hello,

Your Jenkins pipeline completed successfully.

Job: ${JOB_NAME}
Build Number: ${BUILD_NUMBER}
Status: SUCCESS

Build URL: ${BUILD_URL}

Regards,
Jenkins CI/CD
""",
            to: "${EMAIL_RECIPIENT}"
        )
    }

    failure {
        echo 'Pipeline failed. Check the failed stage and console output.'

        emailext(
            subject: "FAILURE: ${JOB_NAME} - Build #${BUILD_NUMBER}",
            body: """
Hello,

Your Jenkins pipeline has failed.

Job: ${JOB_NAME}
Build Number: ${BUILD_NUMBER}
Status: FAILURE

Please check the console output:

${BUILD_URL}console

Regards,
Jenkins CI/CD
""",
            to: "${EMAIL_RECIPIENT}"
        )
    }

    always {
        echo 'Jenkins pipeline execution finished.'
    }
}
}
